# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare local Coop slots with native eager LLM on one CUDA or ROCm GPU."""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from unittest.mock import patch

import torch

from vllm import LLM, SamplingParams, __version__
from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.engine.arg_utils import EngineArgs
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind
from vllm.v1.coop import CoopConfig, CoopOfflineRunner, SlotSpec
from vllm.v1.worker.gpu.attn_utils import get_shared_kv_cache_layers
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.workspace import is_workspace_manager_initialized

SHORT_PROMPT = [30, 31, 32, 33, 34]
LONG_PROMPT = SHORT_PROMPT * 128
PROMPTS = {"short": SHORT_PROMPT, "long": LONG_PROMPT, "seeded": SHORT_PROMPT}


def engine_args(model, path):
    args = json.loads(path.read_text()) if path else {}
    args.pop("kv_cache_memory_bytes", None)
    args.update(
        model=model,
        enforce_eager=True,
        language_model_only=True,
        async_scheduling=False,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enable_extensible_kv_cache=False,
        max_model_len=1024,
        max_num_batched_tokens=512,
        max_num_scheduled_tokens=512,
        max_num_seqs=2,
        skip_tokenizer_init=False,
        stream_interval=1,
    )
    return args


def sampling(case, **overrides):
    options = dict(temperature=0, max_tokens=5, ignore_eos=True)
    if case == "seeded":
        options.update(temperature=0.7, top_k=16, seed=47)
    return SamplingParams(**(options | overrides))


def completion(output):
    assert output.finished
    (result,) = output.outputs
    return dict(
        token_ids=list(result.token_ids),
        text=result.text,
        finish_reason=result.finish_reason,
        stop_reason=result.stop_reason,
    )


def memory():
    torch.accelerator.synchronize()
    free, total = torch.accelerator.get_memory_info()
    stats = torch.accelerator.memory_stats()
    return dict(
        allocated=stats["allocated_bytes.all.current"],
        reserved=stats["reserved_bytes.all.current"],
        device_free=free,
        device_total=total,
    )


def check_closed():
    assert not is_workspace_manager_initialized()
    assert not torch.distributed.is_initialized()
    assert not model_parallel_is_initialized()
    return memory()


def cache_storages(runner):
    return {
        storage.data_ptr(): storage.nbytes()
        for storage in (tensor.untyped_storage() for tensor in runner.kv_caches)
    }


def cache_details(runner, cache):
    cfg = runner.vllm_config
    aliases = get_shared_kv_cache_layers(cfg)
    for layer, target in aliases.items():
        assert runner.kv_caches_by_layer[layer] is runner.kv_caches_by_layer[target]
    (stage,) = cache.pipeline_stages
    return dict(
        dtype=str(cfg.model_config.dtype),
        backends=[backend.get_name() for backend in get_current_attn_backends(cfg)],
        layout=cache.kv_cache_layout,
        block_sizes=[group.block_size for group in cache.kv_cache_groups],
        sliding_window_reach=[
            group.sliding_window_reach for group in cache.kv_cache_groups
        ],
        blocks=cache.num_blocks,
        planned_bytes=cache.num_blocks * stage.bytes_per_block,
        backing_bytes=sum(cache_storages(runner).values()),
        shared_layers=aliases,
    )


def free_blocks(runner):
    return {
        name: slot.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        for name, slot in runner._engine.slots.items()
    }


def check_drained(runner, initial_free):
    for slot in runner._engine.slots.values():
        assert not slot.scheduler.has_requests()
    for slot in runner._engine._worker.slots.values():
        assert not slot.model_runner.req_states.req_id_to_index
        assert slot.model_runner.execute_model_state is None
    for slot in runner._slots.values():
        assert not slot.output_processor.request_states
        assert not slot.output_processor.external_req_ids
    assert free_blocks(runner) == initial_free


@dataclass
class InFlightCancel:
    request_id: str
    dispatched: Event
    accepted: Event
    times: dict[str, float]


class StepTrace:
    def __init__(self, runners):
        self.names = {id(runner): name for name, runner in runners.items()}
        self.steps = []
        self.cancel = None

    def observe(self, execute):
        @wraps(execute)
        def traced(runner, scheduled, *args, **kwargs):
            if scheduled.total_num_scheduled_tokens:
                self.steps.append(
                    dict(
                        model_id=self.names[id(runner)],
                        scheduled_tokens=list(scheduled.num_scheduled_tokens.values()),
                        new_requests=len(scheduled.scheduled_new_reqs),
                        cached_requests=scheduled.scheduled_cached_reqs.num_reqs,
                        computed_tokens=scheduled.scheduled_cached_reqs.num_computed_tokens,
                        output_tokens=scheduled.scheduled_cached_reqs.num_output_tokens,
                    )
                )
            result = execute(runner, scheduled, *args, **kwargs)
            cancel = self.cancel
            if cancel and cancel.request_id in scheduled.num_scheduled_tokens:
                assert scheduled.num_scheduled_tokens[cancel.request_id] == 1
                cancel.times["dispatched"] = monotonic()
                cancel.dispatched.set()
                assert cancel.accepted.wait(10), "Timed out waiting for cancellation"
            return result

        return traced


def run_coop_case(runner, trace, cases):
    trace.steps.clear()
    for name, case in cases.items():
        runner.add_request(name, "same", PROMPTS[case], sampling(case))
    results = {}
    for entry in runner.run_until_complete():
        assert entry.request_id == entry.output.request_id == "same"
        assert entry.model_id not in results
        case = cases[entry.model_id]
        assert entry.output.prompt_token_ids == PROMPTS[case]
        results[entry.model_id] = dict(case=case, output=completion(entry.output))
    assert results.keys() == cases.keys()
    for name in results:
        results[name]["steps"] = [
            step for step in trace.steps if step["model_id"] == name
        ]
    return dict(results=results, step_order=[step["model_id"] for step in trace.steps])


def cancel_decode(runner, trace, names, baseline, max_tokens):
    first, peer = names
    target = runner.add_request(
        first,
        "same",
        SHORT_PROMPT,
        sampling("short", max_tokens=max_tokens, output_kind=RequestOutputKind.DELTA),
    )
    # Admit only the target until its first token has been delivered.
    (delivered,) = runner.step()
    assert delivered.handle == target
    tokens = list(delivered.output.outputs[0].token_ids)
    assert tokens == baseline[first]["token_ids"][:1]
    peer_handle = runner.add_request(peer, "same", SHORT_PROMPT, sampling("short"))
    (peer_first,) = runner.step()
    assert peer_first.handle == peer_handle
    cancel = InFlightCancel(target.internal_request_id, Event(), Event(), {})

    def request_cancel():
        if cancel.dispatched.wait(10) and runner.cancel(target):
            cancel.times["accepted"] = monotonic()
            cancel.accepted.set()

    trace.cancel = cancel
    thread = Thread(target=request_cancel, daemon=True)
    thread.start()
    try:
        (aborted,) = runner.step()
        cancel.times["step_returned"] = monotonic()
    finally:
        trace.cancel = None
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert (
        cancel.times["dispatched"]
        <= cancel.times["accepted"]
        <= cancel.times["step_returned"]
    )
    assert aborted.handle == target and aborted.cancelled
    aborted_output = completion(aborted.output)
    assert aborted_output["token_ids"] == [] and aborted_output["text"] == ""
    assert list(delivered.output.outputs[0].token_ids) == tokens
    (peer_final,) = runner.run_until_complete()
    assert peer_final.handle == peer_handle
    peer_output = completion(peer_final.output)
    assert peer_output == baseline[peer]
    return target, dict(
        outputs={first: aborted_output, peer: peer_output},
        delivered=tokens,
        timing=cancel.times,
    )


def run_cancel_cases(runner, trace, names, baseline):
    first, peer = names
    waiting = runner.add_request(first, "same", SHORT_PROMPT, sampling("short"))
    runner.add_request(peer, "same", SHORT_PROMPT, sampling("short"))
    assert runner.cancel(waiting)
    drained = {
        item.model_id: completion(item.output) for item in runner.run_until_complete()
    }
    assert drained[first]["finish_reason"] == "abort"
    assert drained[first]["token_ids"] == []
    assert drained[peer] == baseline[peer]

    _, running = cancel_decode(runner, trace, names, baseline, max_tokens=5)
    target, final_decode = cancel_decode(runner, trace, names, baseline, max_tokens=2)
    runner.add_request(first, "same", SHORT_PROMPT, sampling("short"))
    assert not runner.cancel(target)
    (reused,) = runner.run_until_complete()
    assert completion(reused.output) == baseline[first]

    text = baseline[first]["text"]
    stop = text.strip()[:1] or text[:1]
    assert stop, f"Slot {first!r} produced no text to use for a stop string"
    runner.add_request(
        first, "same", SHORT_PROMPT, sampling("short", max_tokens=8, stop=stop)
    )
    (stopped,) = runner.run_until_complete()
    output = completion(stopped.output)
    assert output["finish_reason"] == "stop" and output["stop_reason"] == stop
    return dict(
        waiting=drained,
        running=running,
        final_decode=final_decode,
        reused=completion(reused.output),
        stop=output,
    )


def verify_coop(config, repeats):
    with CoopOfflineRunner(config) as runner:
        worker_slots = runner._engine._worker.slots
        models = {name: slot.model_runner for name, slot in worker_slots.items()}
        caches = {
            name: cache_details(models[name], slot.kv_cache_config)
            for name, slot in worker_slots.items()
        }
        order = tuple(models)
        shared_names = []
        if len(order) == 2:
            first_storage, second_storage = map(cache_storages, models.values())
            assert first_storage.keys().isdisjoint(second_storage)
            left, right = (
                model.vllm_config.compilation_config.static_forward_context
                for model in models.values()
            )
            shared_names = sorted(left.keys() & right.keys())
            assert all(left[name] is not right[name] for name in shared_names)
        baseline_free = free_blocks(runner)
        trace = StepTrace(models)
        workloads = []
        cancellations = []
        snapshots = [memory()]
        with patch.object(
            GPUModelRunner, "execute_model", trace.observe(GPUModelRunner.execute_model)
        ):
            assignments = (
                (
                    ("seeded", "seeded"),
                    ("short", "short"),
                    ("long", "short"),
                    ("short", "long"),
                )
                if len(order) == 2
                else (("short",), ("long",), ("seeded",))
            )
            for cases in assignments:
                start = runner._engine._next_slot_index
                workload = run_coop_case(runner, trace, dict(zip(order, cases)))
                workloads.append(workload)
                check_drained(runner, baseline_free)
                if len(order) == 2:
                    count = min(
                        len(result["steps"]) for result in workload["results"].values()
                    )
                    pair = (*order[start:], *order[:start])
                    assert workload["step_order"][: 2 * count] == list(pair) * count, (
                        cases,
                        pair,
                        workload["step_order"],
                    )
            if len(order) == 2:
                baseline = {
                    name: result["output"]
                    for name, result in workloads[1]["results"].items()
                }
                for _ in range(repeats):
                    cancellations.append(
                        run_cancel_cases(runner, trace, order, baseline)
                    )
                    check_drained(runner, baseline_free)
                    snapshots.append(memory())
    return dict(
        caches=caches,
        workloads=workloads,
        cancellations=cancellations,
        common_layer_names=shared_names,
        free_blocks=baseline_free,
        memory=snapshots,
        after_close=check_closed(),
    )


def verify_native(name, args, cache_bytes):
    llm = LLM(**args, kv_cache_memory_bytes=cache_bytes)
    engine = llm.llm_engine
    try:
        core = engine.engine_core.engine_core
        model = core.model_executor.driver_worker.worker.model_runner
        cache = cache_details(model, model.kv_cache_config)
        trace = StepTrace({name: model})
        cases = {}
        with patch.object(
            GPUModelRunner, "execute_model", trace.observe(GPUModelRunner.execute_model)
        ):
            for case, prompt in PROMPTS.items():
                trace.steps.clear()
                (output,) = llm.generate(
                    [TokensPrompt(prompt_token_ids=prompt)],
                    sampling(case),
                    use_tqdm=False,
                )
                assert trace.steps, (name, case)
                cases[case] = dict(
                    case=case, output=completion(output), steps=trace.steps.copy()
                )
    finally:
        engine.engine_core.shutdown()
        engine.renderer.shutdown()
    return dict(cache=cache, cases=cases, after_close=check_closed())


def main():
    if not __debug__:
        raise RuntimeError("This verifier requires Python assertions to be enabled")

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a", "b"):
        parser.add_argument(f"--model-{name}", required=True)
        parser.add_argument(f"--engine-args-{name}", type=Path, help="EngineArgs JSON")
    parser.add_argument("--device-soft-limit-bytes", type=int, required=True)
    parser.add_argument("--safety-margin-bytes", type=int, default=2 << 30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True, help="Result JSON path")
    cli = parser.parse_args()
    if cli.repeats < 1:
        parser.error("--repeats must be at least 1")
    os.environ["VLLM_ENABLE_STARTUP_PLAN"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    args = {
        "a": engine_args(cli.model_a, cli.engine_args_a),
        "b": engine_args(cli.model_b, cli.engine_args_b),
    }

    def config(order, limit):
        return CoopConfig(
            tuple(
                SlotSpec(name, EngineArgs(**args[name]).create_engine_config())
                for name in order
            ),
            limit,
            cli.safety_margin_bytes,
        )

    def save():
        cli.out.parent.mkdir(parents=True, exist_ok=True)
        cli.out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")

    evidence = dict(
        argv=sys.argv,
        vllm=__version__,
        torch=torch.__version__,
        args=args,
        prompts=PROMPTS,
        verified=False,
        coop={},
        native={},
    )
    save()
    evidence["device"] = current_platform.get_device_name()
    evidence["initial_memory"] = memory()
    try:
        with CoopOfflineRunner(config("ab", cli.safety_margin_bytes + 1)):
            raise AssertionError(
                "Coop unexpectedly started with an exhausted KV budget"
            )
    except ValueError as error:
        if "Coop slots 'a', 'b' have no KV cache budget" not in str(error):
            raise
        evidence["initialization_error"] = str(error)
    evidence["after_failed_start"] = check_closed()
    for order in ("ab", "ba", "a", "b"):
        print(f"Verifying Coop slots {order}", flush=True)
        evidence["coop"][order] = verify_coop(
            config(order, cli.device_soft_limit_bytes), cli.repeats
        )
        save()
    for name in args:
        print(f"Verifying native LLM for slot {name}", flush=True)
        dual_cache = evidence["coop"]["ab"]["caches"][name]
        native = verify_native(name, args[name], dual_cache["planned_bytes"])
        evidence["native"][name] = native
        save()
        assert native["cache"] == dual_cache, (name, native["cache"], dual_cache)
        for order, run in evidence["coop"].items():
            if name not in run["caches"]:
                continue
            cache = run["caches"][name]
            for key in (
                "dtype",
                "backends",
                "layout",
                "block_sizes",
                "sliding_window_reach",
            ):
                assert cache[key] == native["cache"][key], (order, name, key)
            for workload in run["workloads"]:
                result = workload["results"][name]
                reference = native["cases"][result["case"]]
                assert result == reference, (order, name, result, reference)
    evidence["verified"] = True
    save()
    print(f"Native and Coop outputs and scheduled workloads match. See {cli.out}")


if __name__ == "__main__":
    main()

"""Measure a vLLM V1 engine with resident, local Qwen weights and token IDs.

Start a fresh process for each configuration. The plugin must be installed
in the engine's Python environment so worker processes discover it too.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from ._records import write_record
    from .thermal import parse, query
else:
    from _records import write_record
    from thermal import parse, query

    # Avoid shadowing the optional Hugging Face "kernels" package with
    # benchmarks/kernels.py when this script is run by absolute path.
    here = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != here]


def telemetry():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return parse(subprocess.check_output(query(gpu), text=True).strip())


def fixture(task):
    path = Path(__file__).parent / "results/titan-v/generation" / f"Qwen2.5-7B-Instruct-{task}.json"
    return json.loads(path.read_text())["prompt_ids"]


def timed_batch(engine, prompts, lengths, arrivals, seq, sampling):
    """Feed requests to the V1 scheduler as earlier requests are decoding."""
    params = [
        sampling(temperature=0.0, max_tokens=n, ignore_eos=True, detokenize=False) for n in lengths
    ]
    ids = [f"probe-{seq}-{i}" for i in range(len(prompts))]
    starts, ends, first, results = {}, {}, {}, {}
    start = time.perf_counter_ns()
    for step in range(sum(lengths) + 32):
        for i, at in enumerate(arrivals):
            if step == at:
                starts[ids[i]] = time.perf_counter_ns()
                engine.add_request(ids[i], {"prompt_token_ids": prompts[i]}, params[i])
        for output in engine.step():
            rid = output.request_id
            if output.outputs and output.outputs[0].token_ids:
                first.setdefault(rid, time.perf_counter_ns())
            if output.finished:
                ends[rid] = time.perf_counter_ns()
                results[rid] = list(output.outputs[0].token_ids)
        if len(results) == len(ids):
            break
    end = time.perf_counter_ns()
    if (
        engine.has_unfinished_requests()
        or set(results) != set(ids)
        or any(len(results[rid]) != n for rid, n in zip(ids, lengths))
    ):
        raise RuntimeError("Incomplete generation")
    if len(ids) > 1 and (starts[ids[-1]] >= ends[ids[0]] or len(set(ends.values())) < 2):
        raise RuntimeError("The staggered requests did not overlap")
    row = {
        "wall_ms": (end - start) * 1e-6,
        "outputs": [results[rid] for rid in ids],
        "arrival_ms": [(starts[rid] - start) * 1e-6 for rid in ids],
        "first_ms": [(first[rid] - starts[rid]) * 1e-6 for rid in ids],
        "finish_ms": [(ends[rid] - start) * 1e-6 for rid in ids],
    }
    if len(ids) == 1:
        row["decode_tps"] = 1e9 * (lengths[0] - 1) / (ends[ids[0]] - first[ids[0]])
    return row


def show_answer(engine, sampling, model):
    """An extra, untimed request for a live Qwen2.5 AWQ walkthrough."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    question = "Why do GPUs help language models?"
    text = (
        "<|im_start|>system\nAnswer in one plain English sentence of at most twelve words."
        "<|im_end|>\n<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n"
    )
    prompt = tok.encode(text, add_special_tokens=False).ids
    params = sampling(
        temperature=0.0,
        max_tokens=48,
        detokenize=False,
        stop_token_ids=[tok.token_to_id("<|im_end|>")],
    )
    engine.add_request("untimed", {"prompt_token_ids": prompt}, params)
    for _ in range(80):
        for out in engine.step():
            if out.request_id != "untimed" or not out.outputs:
                continue
            ids = list(out.outputs[0].token_ids)
            answer = tok.decode(ids, skip_special_tokens=True).strip()
            print(
                "KUDA_EVENT",
                json.dumps(
                    {
                        "event": "answer",
                        "text": answer,
                        "question": question,
                        "finished": out.finished,
                    }
                ),
                flush=True,
            )
            if out.finished:
                if not answer or engine.has_unfinished_requests():
                    raise RuntimeError("Missing or incomplete untimed answer")
                return {"question": question, "prompt_ids": prompt, "ids": ids, "text": answer}
    raise RuntimeError("Timed out on the untimed answer")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--backend", choices=("default", "kuda"), required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--int4", choices=("awq", "gptq"))
    p.add_argument("--engine-projections", action="store_true")
    p.add_argument("--gguf-projections", action="store_true")
    p.add_argument("--dtype", choices=("half", "bfloat16"), default="half")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--memory", type=float, default=0.80)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--fa3", action="store_true", help="Require KUDA FA3 short paged decode")
    p.add_argument(
        "--answer", action="store_true", help="One extra Qwen2.5 AWQ answer after timing"
    )
    p.add_argument(
        "--progress",
        action="store_true",
        help="Print JSON markers after engine initialization and a completed warmup",
    )
    args = p.parse_args()
    if args.fa3 and args.backend != "kuda":
        p.error("--fa3 requires --backend kuda")
    if args.answer and (not args.progress or args.model.name != "Qwen2.5-7B-Instruct-AWQ"):
        p.error("--answer is for the Qwen2.5-7B-Instruct-AWQ progress demo")
    if args.output.exists() or not args.model.exists() or args.warmup < 1 or args.reps < 1:
        p.error("Check paths, warmups, repetitions and backend")
    if args.gguf_projections and (
        args.backend != "kuda" or args.model.suffix.lower() != ".gguf" or args.int4
    ):
        p.error("Choose KUDA with a local Qwen2/2.5 or Qwen3 GGUF")
    if (args.int4 or args.gguf_projections) and args.dtype != "half":
        p.error("Use half precision for low-bit KUDA projections")
    if args.engine_projections and (not args.int4 or args.backend != "kuda"):
        p.error("Use --engine-projections only with KUDA attention and --int4")
    kuda_int4 = bool(args.int4) and args.backend == "kuda" and not args.engine_projections
    os.environ.update(
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1",
        KUDA_VLLM=str(int(args.backend == "kuda")),
        KUDA_VLLM_GGUF=str(int(args.gguf_projections)),
        KUDA_VLLM_INT4=str(int(kuda_int4)),
        KUDA_VLLM_TRACE="1",
        KUDA_VLLM_FA3=str(int(args.fa3)),
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
    )
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    extra = {}
    if args.tokenizer:
        extra["tokenizer"] = str(args.tokenizer.resolve())
    if args.backend == "kuda":
        extra["attention_backend"] = "CUSTOM"
    if args.gguf_projections:
        from kuda.vllm_plugin import gguf_model_class

        extra["hf_overrides"] = {"architectures": [gguf_model_class(args.model)]}
    if kuda_int4:
        extra["quantization"] = "kuda_" + args.int4
    if args.graph:
        extra["compilation_config"] = {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 3, 4],
        }
    spec = {
        "dtype": args.dtype,
        "max_model_len": 256,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 128,
        "gpu_memory_utilization": args.memory,
        "enforce_eager": not args.graph,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": True,
        "disable_log_stats": True,
        "seed": 42,
    }
    data = {
        "vllm": vllm.__version__,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
        "model": args.model.name,
        "backend": args.backend,
        "int4": args.int4,
        "config": spec,
        "warmup": args.warmup,
        "reps": args.reps,
        "initial": telemetry(),
        "runs": {},
    }
    if args.graph:
        data["compilation"] = extra["compilation_config"].copy()
    llm = LLM(model=str(args.model.resolve()), **spec, **extra)
    engine = llm.llm_engine
    if args.progress:
        print("KUDA_EVENT", json.dumps({"event": "loaded", "gpu": data["gpu"]}), flush=True)
    try:
        config = engine.vllm_config
        data["quantization"] = config.model_config.quantization
        data["graph_mode"] = str(config.compilation_config.cudagraph_mode).split(".")[-1]
        context = config.compilation_config.static_forward_context
        data["attention"] = sorted(
            {
                layer.attn_backend.get_name()
                for layer in context.values()
                if getattr(layer, "attn_backend", None) is not None
            }
        )
        if args.backend == "kuda" and data["attention"] != ["CUSTOM"]:
            raise RuntimeError(f"Unexpected attention selection {data['attention']}")
        if args.graph and data["graph_mode"] != "FULL_DECODE_ONLY":
            raise RuntimeError(f"Decode graph not enabled, got {data['graph_mode']}")
        a, b = fixture("list"), fixture("code")
        cases = {
            "single": ([a], [32], [0]),
            "staggered": ([a, b, a, b], [32, 10, 20, 16], [0, 4, 8, 16]),
        }
        for case, (prompts, lengths, arrivals) in cases.items():
            batch = data["runs"][case] = {
                "prompts": prompts,
                "lengths": lengths,
                "steps": arrivals,
                "rows": [],
            }
            for i in range(-args.warmup, args.reps):
                row = timed_batch(engine, prompts, lengths, arrivals, f"{case}-{i}", SamplingParams)
                row["iteration"] = i
                row["gpu"] = telemetry()
                batch["rows"].append(row)
                print(case, i, round(row["wall_ms"], 2), row["gpu"], flush=True)
                if args.progress and case == "single" and i == -1:
                    print(
                        "KUDA_EVENT",
                        json.dumps({"event": "tokens", "ids": row["outputs"][0]}),
                        flush=True,
                    )
            rows = batch["rows"][args.warmup :]
            median = statistics.median(r["wall_ms"] for r in rows)
            print(
                case,
                "median ms",
                median,
                "end-to-end tok/s",
                sum(lengths) * 1e3 / median,
                flush=True,
            )
        if args.backend == "kuda":
            from kuda.vllm_backend import _traced

            data["paths"] = sorted(_traced)
            if not {"prefill", "fa3_decode" if args.fa3 else "decode"} <= _traced:
                raise RuntimeError("KUDA attention did not run")
            if args.gguf_projections:
                from kuda.vllm_gguf import _seen as gguf_seen

                if not gguf_seen:
                    raise RuntimeError("The requested KUDA GGUF method did not run")
                data["gguf_projections"] = sorted(gguf_seen)
            if kuda_int4:
                from kuda.vllm_int4 import _seen

                data["projections"] = sorted(_seen)
                if args.int4 not in _seen:
                    raise RuntimeError("KUDA INT4 did not run")
        if args.answer:
            data["untimed_answer"] = show_answer(engine, SamplingParams, args.model)
    finally:
        engine.engine_core.shutdown(timeout=20)
        cleanup_dist_env_and_memory()
    write_record(args.output, data)


if __name__ == "__main__":
    main()

"""Exercise real vLLM workers, compare greedy IDs and time a cache-cold request on gfx1102."""

import argparse
import json
import os
import time
from pathlib import Path
from statistics import median

from . import rocm_qwen as suite
from ._records import write_record

SMALL = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
QUESTIONS = (
    ("france", "What is the capital of France? Reply with only the city name."),
    ("china", "中国的首都是哪里？请只写城市名。"),
    ("sum", "What is 17 plus 25? Answer only with the number."),
    ("prime", "Complete the sequence of prime numbers with just the next number: 2, 3, 5, 7,"),
    ("long", "Read the following words.\n" + "green blue red " * 112 + "\nWhat is 2+2?"),
)
KV_MIB = {"bf16": 128, "q4": 512, "q6": 512}
TRIALS = 5


def hardware():
    import torch

    from kuda import _hip

    props = _hip.device_info(0)
    return {
        "name": props.name,
        "arch": _hip.ARCH,
        "wave": props.warp_size,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
    }


def independent(path):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .to("cuda")
        .eval()
    )
    data = []
    with torch.inference_mode():
        for case, prompt in QUESTIONS:
            chat = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
            )
            batch = tokenizer([chat], return_tensors="pt", add_special_tokens=False).to("cuda")
            y = model.generate(
                **batch, do_sample=False, max_new_tokens=12, pad_token_id=tokenizer.eos_token_id
            )[0, batch.input_ids.size(1) :].tolist()
            data.append({"case": case, "prompt": batch.input_ids[0].tolist(), "ids": y})
            print(case, len(data[-1]["prompt"]), y, flush=True)
    return {
        "engine": "transformers-eager",
        "version": transformers.__version__,
        "hardware": hardware(),
        "weights": SMALL,
        "rows": data,
    }


def options(args, tag):
    # Engine workers do their own platform detection. Keep registration local
    # to this invocation and avoid enabling any third-party plugin by default.
    custom, gguf = args.backend == "CUSTOM", tag != "bf16"
    packed = gguf and (custom if args.projections is None else args.projections == "kuda")
    enabled = custom or packed
    plugins = (["kuda"] if enabled else []) + (["gguf"] if gguf else [])
    os.environ.update(
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_HOST_IP="127.0.0.1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1",
        KUDA_VLLM=str(int(enabled)),
        KUDA_VLLM_FA3=str(int(custom)),
        KUDA_VLLM_SHORT_DECODE=str(int(args.short_decode)),
        KUDA_VLLM_TRACE=str(int(enabled)),
        KUDA_VLLM_GGUF=str(int(packed)),
        VLLM_PLUGINS=",".join(plugins),
    )
    config = {
        "model": str(args.model.resolve()),
        "dtype": "half" if gguf and not args.packed_bf16 else "bfloat16",
        "max_model_len": 1024,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 256,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "block_size": 16,
        "tensor_parallel_size": 1,
        "kv_cache_memory_bytes": KV_MIB[tag] << 20,
        "gpu_memory_utilization": 0.72,
        "seed": 42,
        "enforce_eager": not args.graph,
        "disable_log_stats": True,
        "generation_config": "vllm",
    }
    if args.backend != "AUTO":
        config["attention_config"] = {"backend": args.backend}
    if gguf:
        os.environ["VLLM_GGUF_USE_CUDA"] = "0"
        config["tokenizer"] = str(args.tokenizer.resolve())
        if packed:
            config["hf_overrides"] = {"architectures": ["KudaQwen3ForCausalLM"]}
    if getattr(args, "sync_warmup", False):
        from kuda.serve import WARMUP_WORKER

        config["worker_cls"] = WARMUP_WORKER
    if args.graph:
        from kuda.serve import decode_graph_config

        config["compilation_config"] = decode_graph_config()
    return config


def sample(llm, prompts, params):
    return llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)


def run_cases(llm, cases, limit, eos):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=limit, stop_token_ids=eos)
    records = []
    for i in range(2):
        replies = sample(llm, [x[1] for x in cases], params)
        rows = []
        for (case, prompt, expected), request in zip(cases, replies, strict=True):
            actual = list(request.outputs[0].token_ids)
            suite.need(list(request.prompt_token_ids) == prompt, "Prompt changed in engine")
            rows.append({"case": case, "ids": actual, "cached": request.num_cached_tokens})
            if actual != expected:
                print("Difference", i, case, actual[:12], expected[:12], flush=True)
        print(
            "Pass",
            i,
            "exact",
            sum(r["ids"] == c[2] for r, c in zip(rows, cases)),
            "/",
            len(cases),
            "cached tokens",
            sum(r["cached"] for r in rows),
            flush=True,
        )
        records.append(rows)
    return records


def timing(llm):
    from vllm import SamplingParams

    suite.need(suite.digest(suite.FIXTURE) == suite.FIXTURE_ID, "Fixture changed")
    prompt = [int(i) for i in suite.FIXTURE.read_text().split()][:128]
    params = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
    rows = []
    for i in range(-2, TRIALS):
        llm.reset_prefix_cache()
        start = time.perf_counter_ns()
        (request,) = sample(llm, [prompt], params)
        elapsed = time.perf_counter_ns() - start
        ids = list(request.outputs[0].token_ids)
        suite.need(len(ids) == 64 and request.num_cached_tokens == 0, "Unexpected cache or length")
        rows.append({"iteration": i, "ns": elapsed, "ids": ids})
    print("End-to-end 128 + 64, median ms", median(r["ns"] for r in rows[2:]) / 1e6, flush=True)
    return rows


def diagnostics(llm, cases, limit, eos):
    """Capture top candidates for the observed BF16 divergences outside timed runs."""
    from vllm import SamplingParams

    def candidates(reply, step):
        output = reply.outputs[0]
        top = sorted(
            ((int(tok), item.logprob) for tok, item in output.logprobs[step].items()),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return {
            "prefix": list(output.token_ids[:step]),
            "winner": output.token_ids[step],
            "cached": reply.num_cached_tokens,
            "top": top,
        }

    llm.reset_prefix_cache()
    params = SamplingParams(temperature=0.0, max_tokens=limit, stop_token_ids=eos, logprobs=5)
    rows = []
    for i in range(2):
        replies = sample(llm, [x[1] for x in cases], params)
        by_name = {case[0]: r for case, r in zip(cases, replies, strict=True)}
        rows.append(
            {"prime": candidates(by_name["prime"], 2), "long": candidates(by_name["long"], 0)}
        )
    llm.reset_prefix_cache()
    prompt = [int(i) for i in suite.FIXTURE.read_text().split()][:128]
    params = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True, logprobs=5)
    (result,) = sample(llm, [prompt], params)
    record = {"chat": rows, "code": candidates(result, 62)}
    print(
        "Top candidates",
        [item["prime"]["top"][:2] for item in rows],
        record["code"]["top"][:2],
        flush=True,
    )
    return record


def measure(args, tag, digest):
    if tag == "bf16":
        ref = json.loads(args.reference.read_bytes())
        suite.need(ref["weights"] == SMALL and ref["engine"] == "transformers-eager", "Reference")
        cases = [(r["case"], r["prompt"], r["ids"]) for r in ref["rows"]]
        limit, eos = 12, [151645]
    else:
        cases, limit, eos = suite.reference(tag)
    config = options(args, tag)
    import vllm
    from vllm import LLM

    start = time.perf_counter_ns()
    llm = LLM(**config)
    try:
        ready = time.perf_counter_ns() - start
        replies = run_cases(llm, cases, limit, eos)
        trials = [] if args.diagnose or args.trace_only else timing(llm)
        record = {
            "engine": "vllm",
            "version": vllm.__version__,
            "hardware": hardware(),
            "model": tag,
            "weights": digest,
            "backend": args.backend,
            "graph": args.graph,
            "dtype": config["dtype"],
            "kv_mib": KV_MIB[tag],
            "start_ns": ready,
            "replies": replies,
            "fixture": suite.FIXTURE_ID,
            "timings": trials,
        }
        if args.sync_warmup:
            record["warmup_worker"] = config["worker_cls"]
        if args.projections is not None:
            record["projection_override"] = args.projections
        if args.diagnose:
            record["diagnostics"] = diagnostics(llm, cases, limit, eos)
        if args.backend == "CUSTOM":
            from kuda import _hip

            record["serving_source"] = _hip.fingerprint(_hip.serving_sources())
            record["fa3_image"] = _hip._digest(_hip._image("fa3"))
            if args.short_decode:
                record["short_source"] = _hip.fingerprint(_hip.short_sources())
                record["short_image"] = _hip._digest(_hip._image("short"))
            if args.packed_bf16:
                record["packed_source"] = _hip.fingerprint(_hip.packed_bf16_sources())
                record["packed_image"] = _hip._digest(_hip._image("qbf16"))
        return record
    finally:
        if hasattr(llm, "shutdown"):
            llm.shutdown()
        elif vllm.__version__ == "0.35.0":
            llm.llm_engine.engine_core.shutdown(timeout=30)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--backend", choices=["transformers", "CUSTOM", "TRITON_ATTN", "AUTO"], default="CUSTOM"
    )
    p.add_argument("--reference", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--sync-warmup", action="store_true", help="Fence synthetic sampling steps")
    p.add_argument(
        "--projections",
        choices=("engine", "kuda"),
        help="Override GGUF projections independently of --backend in an FP16 graph control",
    )
    p.add_argument("--packed-bf16", action="store_true", help="Use BF16 activations with Q4_K/Q6_K")
    p.add_argument("--short-decode", action="store_true", help="Use the single-pass HIP cache read")
    p.add_argument("--diagnose", action="store_true", help="BF16 top-five replay without timing")
    p.add_argument(
        "--trace-only",
        action="store_true",
        help="Replay both passes under rocprofv3 without timing",
    )
    args = p.parse_args()
    if args.sync_warmup and (not args.graph or args.backend == "transformers"):
        p.error("Use --sync-warmup with a vLLM graph run")
    if args.projections is not None and (
        args.model.is_dir()
        or not args.graph
        or args.diagnose
        or args.trace_only
        or args.packed_bf16
        or args.short_decode
        or (args.backend, args.projections) not in {("AUTO", "kuda"), ("CUSTOM", "engine")}
    ):
        p.error(
            "GGUF FP16 control requires --graph and either AUTO with kuda or CUSTOM with engine"
        )
    if args.trace_only and (args.diagnose or args.backend != "CUSTOM"):
        p.error("Use --trace-only on its own with the KUDA backend")
    if args.short_decode and args.backend != "CUSTOM":
        p.error("Use --short-decode with the KUDA backend")
    if args.diagnose and (not args.model.is_dir() or args.backend == "transformers"):
        p.error("Use --diagnose for the BF16 vLLM model")
    if args.output.exists():
        p.error("Choose a new output file")
    if args.model.is_dir():
        if args.packed_bf16:
            p.error("Use --packed-bf16 with a GGUF file")
        digest = suite.digest(args.model / "model.safetensors")
        if digest != SMALL:
            p.error("Expected Qwen2.5-0.5B-Instruct at the pinned revision")
        if args.backend == "transformers":
            write_record(args.output, independent(args.model))
            return
        if not args.reference:
            p.error("Provide --reference from the Transformers run")
        tag = "bf16"
    else:
        digest = suite.digest(args.model)
        tag = next((k for k, v in suite.MODELS.items() if v == digest), None)
        if tag not in ("q4", "q6") or args.backend not in ("CUSTOM", "AUTO") or not args.tokenizer:
            p.error("Expected Qwen3-8B Q4_K_M/Q6_K with --tokenizer and CUSTOM or AUTO")
    write_record(args.output, measure(args, tag, digest))


if __name__ == "__main__":
    main()

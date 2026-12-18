"""Offline, serial probe for the read-only KUDA deployment template."""

import argparse
import json
import os
import sys
from pathlib import Path

from qwen35_inputs import MODELS, TOKENIZER, ensure


def identity(torch):
    if os.geteuid() == 0:
        raise RuntimeError("Run the local probe without root")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Require exactly one visible CUDA device")
    props = torch.cuda.get_device_properties(0)
    expected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not expected.startswith("GPU-") or not getattr(props, "uuid", None):
        raise RuntimeError("Require GPU UUID selection and a runtime that reports the UUID")
    if str(props.uuid).lower().removeprefix("gpu-") != expected.lower()[4:]:
        raise RuntimeError("The selected CUDA device does not match the requested GPU")
    return {
        "name": props.name,
        "sm": 10 * props.major + props.minor,
        "visible_cuda_devices": 1,
        "uuid_matches": True,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "route", "ask", "tests"))
    parser.add_argument("--variant", choices=MODELS, default="0.8B")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--tiled", action="store_true")
    args = parser.parse_args()
    if args.tiled and (args.mode != "route" or args.variant != "9B"):
        parser.error("--tiled is only for route --variant 9B")
    import torch

    from kuda.doctor import check_device

    info = identity(torch)
    if args.mode == "tests":
        import pytest

        os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        print(json.dumps(info), flush=True)

        class Inventory:
            def __init__(self):
                self.passed = self.skipped = 0

            def pytest_runtest_logreport(self, report):
                if report.skipped:
                    self.skipped += 1
                if report.when == "call" and report.passed:
                    self.passed += 1

        counts = Inventory()
        code = pytest.main(["-p", "no:cacheprovider", "-q", "-x", "/app/tests"], plugins=[counts])
        if code or counts.skipped or not counts.passed:
            raise RuntimeError("At least one numerical test was skipped, failed or missing")
        print(json.dumps({**info, "passed": counts.passed, "skipped": counts.skipped}), flush=True)
        return
    if args.mode in ("check", "smoke"):
        report = check_device(0, full=args.full)
        info.update(
            numerics="passed",
            linear=sorted(report["linear"]),
            attention=sorted(report["attention"]),
        )
    if args.mode != "check":
        from tokenizers import Tokenizer

        from kuda.qwen35 import Qwen35
        from kuda.qwen35 import answer as generate
        from kuda.routing import Qwen35Router

        _, _, name, size, sha, _ = MODELS[args.variant]
        model_file, tok_file = Path("/model/weights.gguf"), Path("/model/tokenizer.json")
        ensure(tok_file, "", 12807982, TOKENIZER, offline=True, quiet=True)
        ensure(model_file, "", size, sha, offline=True, quiet=True)
        tok = Tokenizer.from_file(str(tok_file))
        model = Qwen35(model_file)
        info.update(model=name, sha256=sha)
        if args.mode == "route":
            router = Qwen35Router(
                model, tok, graph_tokens=0 if args.tiled else 32, tiled=args.tiled
            )
            info.update(prefix=len(router.prefix), buckets=list(router.buckets))
            print(json.dumps(info), flush=True)
            for line in sys.stdin:
                label, scores = router(line.strip())
                print(json.dumps({"label": label, "scores": scores}), flush=True)
            return
        session = model.session(capacity=512, adaptive=True)

        def answer(text):
            return generate(session, tok, text)

        if args.mode == "ask":
            print(json.dumps(info), flush=True)
            for line in sys.stdin:
                print(json.dumps({"answer": answer(line.strip())}, ensure_ascii=False), flush=True)
            return
        reference = "What is the capital of France? Only give the name."
        results = [answer(reference), answer("计算 13 + 29。仅输出数字。"), answer(reference)]
        if results != ["Paris", "42", "Paris"]:
            raise ValueError("Unexpected answers or stale session state")
        info.update(smoke=results, peak_torch_mib=round(torch.cuda.max_memory_allocated() / 2**20))
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

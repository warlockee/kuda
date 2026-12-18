"""External controls for the 16 bilingual standalone-cache regression cases.

Reuse the same pinned, unmodified llama.cpp and backend sampler as in the
speed control. Run one request per fresh process and ignore all timings.
Then generate on the pre-FA3 path with both original prefill and decode.
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kuda.generate import encode
from kuda.model import Decoder

if __package__:
    from . import fa3_baseline as baseline
    from . import fa3_models as models
    from . import fa3_quality as quality
    from . import fa3_replay as replay
    from ._records import write_record
else:
    import fa3_baseline as baseline
    import fa3_models as models
    import fa3_quality as quality
    import fa3_replay as replay
    from _records import write_record


def llama(args, model, ids, stop, libraries):
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            key: os.environ[key]
            for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
            if key in os.environ
        }
        env.update(PATH="/usr/bin:/bin", LANG="C.UTF-8", TMPDIR=tmp, HOME=tmp)
        if args.library_dir:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(str(p.resolve()) for p in args.library_dir)
        exe = args.runner.resolve()
        info = subprocess.check_output(["ldd", exe], env=env, text=True)
        linked = re.findall(r"(lib(?:llama|ggml)[^ ]*) => (.+?) \(0x[0-9a-f]+\)", info)
        if (
            any(s in info for s in ("not found", "libtorch", "libpython", "libkuda"))
            or {lib: models.digest(Path(p)) for lib, p in linked} != libraries
        ):
            raise ValueError("Unexpected llama.cpp libraries")
        source = Path(tmp) / "input.ids"
        source.write_text(" ".join(map(str, [quality.LIMIT, *stop, *ids])) + "\n")
        call = subprocess.run(
            [exe, model.resolve(), source, str(len(ids)), "1", "0", "--generate"],
            env=env,
            timeout=180,
            capture_output=True,
            text=True,
            check=True,
        )
        if (
            "offloaded 37/37 layers to GPU" not in call.stderr
            or "using device CUDA0 " not in call.stderr
            or not re.search(r"flash_attn\s*= enabled", call.stderr)
            or "NVIDIA TITAN V" not in call.stderr
        ):
            raise RuntimeError("Missing full TITAN V offload")
        return json.loads(call.stdout)["top1"]


@torch.inference_mode()
def main(args):
    root = args.root / "models"
    path = root / "Qwen3-8B-GGUF" / models.FILES[args.workload]
    tokenizer = root / "Qwen3-8B/tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    stop = [tok.token_to_id(tag) for tag in ("<|im_end|>", "<|endoftext|>")]
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA TITAN V":
        raise ValueError("Expose TITAN V alone")
    record = {
        **baseline.provenance(args.llama_source, args.runner),
        "sm": 70,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "images": replay.images(),
        "suite_sha256": models.digest(Path(__file__)),
        "fixture_sha256": models.digest(Path(quality.__file__)),
        "workload": args.workload,
        "weights_sha256": models.digest(path),
        "tokenizer_sha256": models.digest(tokenizer),
        "limit": quality.LIMIT,
        "stop": stop,
        "results": [],
    }
    for name, question, target in quality.CASES:
        record["results"].append({"case": name, "input": encode(tok, question), "target": target})
    for mode in ("llama", "previous"):
        if mode == "previous":
            model = Decoder.load(path, device="cuda:0")
            session = model.session(quality.CAPACITY, graph=True)
        for row in record["results"]:
            temp = models.temperature(args.smi_index)
            prompt = row["input"]
            if mode == "llama":
                ids = llama(args, path, prompt, stop, record["libraries"])
            else:
                logits = session.prefill(torch.tensor([prompt], device="cuda"))
                ids = []
                for _ in range(quality.LIMIT):
                    token = logits.argmax(-1)
                    ids.append(token.item())
                    if ids[-1] in stop or len(ids) == quality.LIMIT:
                        break
                    logits = session.step(token, copy=False)
            if not ids or (ids[-1] not in stop and len(ids) != quality.LIMIT):
                raise ValueError("Incomplete control")
            text = tok.decode(ids[:-1] if ids[-1] in stop else ids, skip_special_tokens=False)
            row[mode] = {
                "start_c": temp,
                "ids": ids,
                "text": text,
                "correct": quality.score(text, row["target"]),
            }
            print(mode, row["case"], row[mode]["correct"], flush=True)
    write_record(args.output, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("workload", choices=tuple(models.FILES))
    parser.add_argument("llama_source", type=Path)
    parser.add_argument("runner", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smi-index", type=int, required=True)
    parser.add_argument("--library-dir", type=Path, action="append", default=[])
    main(parser.parse_args())

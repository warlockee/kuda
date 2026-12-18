"""Check the CPU vLLM host over a private Unix socket with reassembled PTX.

Use this only from a source checkout. A temporary test-only plugin injects
ReplayDevice in the benchmark worker. The installed KUDA loader always checks
the real SM and has no replay switch. No Kepler timing is inferred here.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

if __package__:
    from ._records import write_record
    from .kepler_models import OUT, TITAN, inputs, load
    from .kepler_replay import LABEL, ROOT, ReplayDevice, prepare
    from .verify_kepler import require
    from .verify_replay import RECORD, check
else:
    from _records import write_record
    from kepler_models import OUT, TITAN, inputs, load
    from kepler_replay import LABEL, ROOT, ReplayDevice, prepare
    from verify_kepler import require
    from verify_replay import RECORD, check

DEFAULT = OUT.with_name("kepler-vllm")
LENGTH = 12
CAPACITY = 256
CHAT = "List four even numbers, one per line."
SAMPLES = ["completion", "short", "repeat", "chat", "stream"]


class CheckedReplayDevice(ReplayDevice):
    """Optional pauses between tokens for correctness-only runs on a warm board."""

    def __init__(self, ordinal, folder):
        super().__init__(ordinal, folder)
        self.monitor = os.environ.get("KUDA_BENCH_SMI_INDEX")
        self.steps = 0

    def _cool(self):
        self.synchronize()
        deadline = time.monotonic() + 120
        threshold = 75
        while True:
            value = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    self.monitor,
                    "--query-gpu=name,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            ).strip()
            name, temp = value.rsplit(", ", 1)
            require(name == self.identify()["gpu"], "Check the nvidia-smi index")
            if int(temp) < threshold:
                return
            if time.monotonic() > deadline:
                raise TimeoutError("GPU cooldown timed out")
            if threshold == 75:
                print(f"Pausing replay at {temp} C", flush=True)
            threshold = 70
            time.sleep(2)

    def _launch(self, name, count, *params):
        if self.monitor is not None and name == "kp_gather":
            if self.steps % 12 == 0:
                self._cool()
            self.steps += 1
        super()._launch(name, count, *params)


def register_replay():
    """vLLM test entry point, installed only inside the temporary directory."""
    from kuda.kepler import vllm_model

    folder = Path(os.environ["KUDA_BENCH_REPLAY_DIR"])
    meta = load(folder / "replay.json")
    require(meta["evidence"] == LABEL and meta["executed_sm"] == 70, "Replay metadata")

    class ObservedDevice(CheckedReplayDevice):
        def __init__(self, ordinal):
            super().__init__(ordinal, folder)
            self.observed = False

        def _launch(self, name, count, *params):
            super()._launch(name, count, *params)
            if name == "kp_attention" and not self.observed:
                self.synchronize()
                write_record(
                    folder / "worker.json",
                    {**self.identify(), "kernel": name, "image": meta["executed_sha256"]},
                )
                self.observed = True

    vllm_model.Device = ObservedDevice


def replay_env(folder):
    dist = folder / "kuda_bench_replay-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: kuda-bench-replay\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text(
        "[vllm.general_plugins]\nkuda_bench_replay = benchmarks.kepler_vllm:register_replay\n"
    )
    path = [str(folder), str(ROOT), str(ROOT / "src")]
    if os.environ.get("PYTHONPATH"):
        path.append(os.environ["PYTHONPATH"])
    return {
        "KUDA_BENCH_REPLAY_DIR": str(folder),
        "VLLM_PLUGINS": "kuda,kuda_bench_replay",
        "PYTHONPATH": os.pathsep.join(path),
    }


@contextmanager
def server(folder, config, weights, *, replay, ordinal=0):
    import httpx

    from kuda.kepler.serve import command

    sock = folder / "http.sock"
    options, cmd, _ = command(
        [
            str(weights),
            "--config",
            str(config),
            "--context",
            str(CAPACITY),
            "--device",
            str(ordinal),
            "--uds",
            str(sock),
        ]
    )
    require("--host" not in cmd and "--port" not in cmd and "--uds" in cmd, "Local socket only")
    env = {**os.environ, **options}
    if replay:
        env.update(replay_env(folder))
    else:
        env.pop("KUDA_BENCH_REPLAY_DIR", None)
        require(env["VLLM_PLUGINS"] == "kuda", "Unexpected native plugin configuration")
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        transport = httpx.HTTPTransport(uds=str(sock))
        with httpx.Client(
            transport=transport, base_url="http://localhost", timeout=900, trust_env=False
        ) as client:
            deadline = time.monotonic() + 300
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"Local vLLM startup failed with {proc.returncode}")
                if time.monotonic() > deadline:
                    raise TimeoutError("vLLM health check")
                try:
                    if client.get("/health", timeout=5).is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.5)
            yield client
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    require(proc.returncode == 0, f"vLLM shutdown status {proc.returncode}")


def requests(client, ids):
    args = {
        "model": "kuda-kepler",
        "temperature": 0,
        "ignore_eos": True,
        "max_tokens": LENGTH,
        "return_token_ids": True,
    }
    prompts = [ids[:128], ids[:27], ids[:128]]

    def post(endpoint, **kwargs):
        response = client.post("/v1/" + endpoint, json={**args, **kwargs})
        if not response.is_success:
            raise ValueError(f"{endpoint} returned {response.status_code}: {response.text[:400]}")
        return response.json()

    batch = post("completions", prompt=prompts)
    choices = sorted(batch["choices"], key=lambda x: x["index"])
    require([x["index"] for x in choices] == [0, 1, 2], "Missing or duplicate prompt")
    require(all(x["finish_reason"] == "length" for x in choices), "Short completion")
    require([x["prompt_token_ids"] for x in choices] == prompts, "Mismatched input")
    answers = [x["token_ids"] for x in choices]
    chat = post("chat/completions", messages=[{"role": "user", "content": CHAT}])
    (choice,) = chat["choices"]
    require(choice["finish_reason"] == "length", "Short chat")
    prompts.append(chat["prompt_token_ids"])
    answers.append(choice["token_ids"])
    streamed = []
    chunks = 0
    done = False
    with client.stream(
        "POST", "/v1/completions", json={**args, "prompt": prompts[1], "stream": True}
    ) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            if not line or line.startswith(":"):
                continue
            require(line.startswith("data: ") and not done, "Invalid SSE line")
            if line == "data: [DONE]":
                done = True
                continue
            event = json.loads(line[6:])
            for chunk in event["choices"]:
                require(chunk["index"] == 0, "Unexpected stream index")
                if chunk.get("token_ids"):
                    chunks += 1
                    streamed.extend(chunk["token_ids"])
    require(done and chunks > 1, "Missing or unchunked response")
    prompts.append(prompts[1])
    answers.append(streamed)
    return prompts, answers, chunks


def digest(path):
    result = sha256()
    with path.open("rb") as fp:
        while block := fp.read(8 << 20):
            result.update(block)
    return result.hexdigest()


def configuration(config):
    return {
        f: digest(config / f) for f in ("config.json", "tokenizer.json", "tokenizer_config.json")
    }


def collect(toolkit, weights, config, folder):
    from kuda.kepler.model import Model

    info, ids, fixture = inputs(weights.name)
    require(
        weights.stat().st_size == info["bytes"] and digest(weights) == info["sha256"],
        "GGUF input mismatch",
    )
    versions = {
        n: importlib.metadata.version(n)
        for n in ("vllm", "torch", "transformers", "tokenizers", "gguf")
    }
    require(
        versions["torch"].endswith("+cpu") and versions["vllm"].endswith("+cpu"), "Use CPU wheels"
    )
    meta = prepare(toolkit, 30, 70, folder)
    with server(folder, config, weights, replay=True) as client:
        prompts, tokens, chunks = requests(client, ids)
    worker = load(folder / "worker.json")
    model = Model(weights)
    with CheckedReplayDevice(0, folder) as device:
        session = model.session(device, CAPACITY)
        direct = [session.generate(seq, LENGTH) for seq in prompts]
    return {
        **meta,
        "versions": versions,
        "worker": worker,
        "model": weights.name,
        "sha256": info["sha256"],
        "fixture_sha256": fixture,
        "vocab": model.vocab,
        "config": configuration(config),
        "chat": CHAT,
        "stream_chunks": chunks,
        "requests": [
            {"type": case, "prompt": q, "server": a, "direct": ref}
            for case, q, a, ref in zip(SAMPLES, prompts, tokens, direct, strict=True)
        ],
    }


def verify(row):
    name = row["model"]
    info, ids, fixture = inputs(name)
    previous = load(OUT / (Path(name).stem + ".json"))
    for k in (
        "source_sha256",
        "compute",
        "toolkit",
        "executed_sm",
        "executed_sha256",
        "ptx_sha256",
        "gpu",
        "cuda_driver_api",
        "native_targets_sharing_ptx",
    ):
        require(row[k] == previous[k], f"Inconsistent replay metadata for {k}")
    require(
        row["evidence"] == LABEL and row["executed_sm"] == 70 and row["compute"] == 30,
        "Wrong hardware label",
    )
    require(
        row["sha256"] == info["sha256"] and row["fixture_sha256"] == fixture,
        "Wrong model or prompt",
    )
    require(
        row["versions"]["vllm"] == "0.35.0+cpu" and row["versions"]["torch"] == "2.14.0+cpu",
        "CPU engine mismatch",
    )
    require(
        row["worker"]
        == {
            "gpu": row["gpu"],
            "cuda_driver_api": row["cuda_driver_api"],
            "kernel": "kp_attention",
            "image": row["executed_sha256"],
        },
        "Worker execution mismatch",
    )
    require(
        set(row["config"]) == {"config.json", "tokenizer.json", "tokenizer_config.json"}
        and all(re.fullmatch("[0-9a-f]{64}", v) for v in row["config"].values()),
        "Missing configuration hash",
    )
    count = verify_requests(row, ids)
    require(
        row["requests"][0]["server"][0] == previous["top1"][0],
        "First prediction differs from fixed-prefix test",
    )
    return count


def verify_requests(row, ids):
    cases = row["requests"]
    require([x["type"] for x in cases] == SAMPLES and row["chat"] == CHAT, "Missing request")
    require(
        [cases[i]["prompt"] for i in (0, 1, 2, 4)] == [ids[:128], ids[:27], ids[:128], ids[:27]],
        "Wrong prompt IDs",
    )
    require(
        cases[0]["server"] == cases[2]["server"] and cases[1]["server"] == cases[4]["server"],
        "Request reset or stream mismatch",
    )
    require(
        type(row["stream_chunks"]) is int and 1 < row["stream_chunks"] <= LENGTH, "Invalid stream"
    )
    require(type(row["vocab"]) is int and 0 < row["vocab"] <= 1 << 24, "Invalid vocabulary")
    for sample in cases:
        prompt, tokens = sample["prompt"], sample["server"]
        require(
            0 < len(prompt) <= CAPACITY - LENGTH and len(tokens) == LENGTH,
            "Incorrect sequence length",
        )
        require(
            all(
                type(x) is int and 0 <= x < row["vocab"] for x in prompt + tokens + sample["direct"]
            ),
            "Invalid token",
        )
        require(tokens == sample["direct"], "Different token IDs from direct KUDA")
    return len(cases) * LENGTH


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--toolkit", type=Path)
    p.add_argument("--directory", type=Path, default=DEFAULT)
    p.add_argument("--smi-index", type=int, help="Physical nvidia-smi index for optional cooldowns")
    args = p.parse_args()
    if args.smi_index is not None:
        if args.smi_index < 0:
            p.error("Expected a nonnegative device index")
        os.environ["KUDA_BENCH_SMI_INDEX"] = str(args.smi_index)
    check(load(RECORD))
    if any((args.model, args.config, args.toolkit)):
        if not all((args.model, args.config, args.toolkit)):
            p.error("Provide --model, --config and --toolkit together")
        args.directory.mkdir(parents=True, exist_ok=True)
        dest = args.directory / (args.model.stem + ".json")
        if dest.exists():
            p.error("Refusing to overwrite a record")
        with tempfile.TemporaryDirectory() as tmp:
            row = collect(args.toolkit, args.model, args.config, Path(tmp))
            count = verify(row)
            write_record(dest, row)
            print(f"Matched {count} generated tokens over HTTP for {args.model.name}")
        return
    names = set(load(TITAN / "manifest.json")["checkpoints"])
    paths = sorted(args.directory.glob("*.json"))
    require({p.stem + ".gguf" for p in paths} == names, "Incomplete vLLM test matrix")
    total = 0
    for path in paths:
        row = load(path)
        require(row["model"] == path.stem + ".gguf", "Filename mismatch")
        total += verify(row)
    print(
        f"Verified {total} generated tokens across {len(paths)} HTTP servers using TITAN V replay. Kepler hardware remains untested."
    )


if __name__ == "__main__":
    main()

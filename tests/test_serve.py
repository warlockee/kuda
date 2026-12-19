import json

import pytest

from kuda.serve import command


@pytest.mark.parametrize("method", ["awq", "gptq", None])
def test_local_server(tmp_path, method):
    cfg = {"quantization_config": {"quant_method": method}} if method else {}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    env, cmd, dry = command([str(tmp_path), "--port", "8732", "--dry-run"])
    assert dry and env["HF_HUB_OFFLINE"] == env["KUDA_VLLM"] == "1"
    assert env["KUDA_VLLM_FA3"] == "0"
    selected, args, _ = command([str(tmp_path), "--fa3", "--dry-run"])
    assert selected["KUDA_VLLM_FA3"] == "1" and "--fa3" not in args
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--attention-backend") + 1] == "CUSTOM"
    assert cmd[cmd.index("--port") + 1] == "8732"
    graph = json.loads(cmd[cmd.index("--compilation-config") + 1])
    assert graph["cudagraph_mode"] == "FULL_DECODE_ONLY"
    if method:
        assert "kuda_" + method in cmd and env["KUDA_VLLM_INT4"] == "1"
        auto, alternative, _ = command([str(tmp_path), "--engine-projections"])
        assert auto["KUDA_VLLM_INT4"] == "0" and "--quantization" not in alternative
        assert auto["KUDA_VLLM"] == "1" and "CUSTOM" in alternative
        with pytest.raises(SystemExit):
            command([str(tmp_path), "--dtype", "bfloat16"])
    else:
        assert "--quantization" not in cmd and env["KUDA_VLLM_INT4"] == "0"
        with pytest.raises(SystemExit):
            command([str(tmp_path), "--engine-projections"])


@pytest.mark.parametrize("version", ["0.19.1", "0.35.0+rocm", "0.35.1"])
def test_decode_graph_sizes(tmp_path, monkeypatch, version):
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr("importlib.metadata.version", lambda _: version)
    _, cmd, _ = command([str(tmp_path)])
    config = json.loads(cmd[cmd.index("--compilation-config") + 1])
    field = (
        "decode_cudagraph_capture_request_sizes" if "0.35" in version else "cudagraph_capture_sizes"
    )
    assert config == {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", field: [1, 2, 3, 4]}


def test_bf16_cache_budget(tmp_path, monkeypatch):
    import torch

    (tmp_path / "config.json").write_text("{}")
    args = [str(tmp_path), "--dtype", "bfloat16", "--fa3", "--prefix-cache"]
    env, cmd, _ = command(args)
    assert env["KUDA_VLLM_FA3"] == "1" and "--enable-prefix-caching" in cmd
    assert "--kv-cache-memory-bytes" not in cmd
    _, cmd, _ = command(args + ["--kv-mib", "128"])
    assert cmd[cmd.index("--kv-cache-memory-bytes") + 1] == str(128 << 20)
    assert cmd[cmd.index("--dtype") + 1] == "bfloat16"
    with pytest.raises(SystemExit):
        command(args + ["--kv-mib", "0"])
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(SystemExit):
        command([*args, "--short-decode"])
    monkeypatch.setattr(torch.version, "hip", "test")
    with pytest.raises(SystemExit):
        command([str(tmp_path), "--short-decode"])
    env, _, _ = command([*args, "--short-decode"])
    assert env["KUDA_VLLM_SHORT_DECODE"] == "1"


def test_sync_warmup_is_opt_in(tmp_path, monkeypatch):
    import torch

    (tmp_path / "config.json").write_text("{}")
    args = [str(tmp_path), "--dry-run"]
    monkeypatch.setattr(torch.version, "hip", "test")
    assert "--worker-cls" not in command(args)[1]
    args.append("--sync-warmup")
    _, cmd, _ = command(args)
    assert cmd[cmd.index("--worker-cls") + 1] == "kuda._rocm_worker.WarmupWorker"
    with pytest.raises(SystemExit):
        command([*args, "--eager"])
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(SystemExit):
        command(args)


@pytest.mark.parametrize("case", ["normal", "failure", "capture", "unsupported", "world"])
def test_warmup_scope(monkeypatch, case):
    import runpy
    import sys
    from types import SimpleNamespace

    import torch

    from kuda import _hip

    order = []
    grammar = object()

    class FakeWorker:
        parallel_config = SimpleNamespace(world_size=2 if case == "world" else 1)

        def compile_or_warm_up_model(self):
            assert self.sample_tokens(grammar) is grammar
            if case == "failure":
                raise RuntimeError("synthetic exception")
            return 7

        def sample_tokens(self, value):
            order.append("sample")
            return value

    version = "0.35.1" if case == "unsupported" else "0.35.0+rocm"
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__=version))
    monkeypatch.setitem(
        sys.modules, "vllm.v1.worker.gpu_worker", SimpleNamespace(Worker=FakeWorker)
    )
    monkeypatch.setattr(_hip, "device_info", lambda device: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: case == "capture")
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: order.append("sync"))
    worker = runpy.run_module("kuda._rocm_worker")["WarmupWorker"]()
    if case == "normal":
        assert worker.compile_or_warm_up_model() == 7
    else:
        message = {
            "failure": "synthetic exception",
            "capture": "did not run",
            "unsupported": "0.35.0",
            "world": "single GPU",
        }[case]
        with pytest.raises(RuntimeError, match=message):
            worker.compile_or_warm_up_model()
    if case in ("normal", "failure"):
        assert order == ["sync", "sample", "sync"]
    else:
        assert order == (["sample"] if case == "capture" else [])
    order.clear()
    assert worker.sample_tokens(grammar) is grammar
    assert order == ["sample"]


def test_gguf_server(tmp_path):
    path = tmp_path / "local.gguf"
    path.touch()
    for args in ([], ["--memory", "1.5"], ["--port", "0"], ["--host", "0.0.0.0"]):
        with pytest.raises(SystemExit):
            command([str(path), *args])
    _, cmd, dry = command([str(path), "--tokenizer", str(tmp_path), "--eager"])
    assert not dry and "--enforce-eager" in cmd and "--compilation-config" not in cmd
    assert cmd[cmd.index("--tokenizer") + 1] == str(tmp_path.resolve())


@pytest.mark.parametrize("arch", ["qwen2", "qwen3", "llama", "qwen3moe"])
def test_gguf_projection_routing(tmp_path, arch, monkeypatch):
    import numpy as np
    import torch

    gguf = pytest.importorskip("gguf")
    path = tmp_path / "unnamed.gguf"
    writer = gguf.GGUFWriter(path, arch=arch)
    writer.add_tensor("matrix", np.ones((16, 32), dtype=np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    args = [str(path), "--tokenizer", str(tmp_path), "--gguf-projections"]
    if arch not in ("qwen2", "qwen3"):
        with pytest.raises(SystemExit):
            command(args)
        return
    env, cmd, _ = command(args)
    assert env["KUDA_VLLM_GGUF"] == "1"
    assert json.loads(cmd[cmd.index("--hf-overrides") + 1]) == {
        "architectures": [f"Kuda{arch.capitalize()}ForCausalLM"]
    }
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(SystemExit):
        command([*args, "--dtype", "bfloat16"])
    monkeypatch.setattr(torch.version, "hip", "test")
    env, cmd, _ = command([*args, "--dtype", "bfloat16"])
    assert env["VLLM_GGUF_USE_CUDA"] == "0"
    assert cmd[cmd.index("--dtype") + 1] == "bfloat16"


def test_chunk_and_prefix_options(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    _, args, _ = command([str(tmp_path), "--context", "320"])
    assert "--no-enable-prefix-caching" in args
    assert args[args.index("--max-num-batched-tokens") + 1] == "320"
    _, args, _ = command([str(tmp_path), "--prefix-cache", "--chunk", "32"])
    assert "--enable-prefix-caching" in args and "--no-enable-prefix-caching" not in args
    assert args[args.index("--max-num-batched-tokens") + 1] == "32"
    for n in ("-1", "0", "3"):
        with pytest.raises(SystemExit):
            command([str(tmp_path), "--chunk", n])

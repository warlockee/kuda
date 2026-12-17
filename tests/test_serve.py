import json

import pytest

from kuda.serve import command


@pytest.mark.parametrize("method", ["awq", "gptq", None])
def test_local_server(tmp_path, method):
    cfg = {"quantization_config": {"quant_method": method}} if method else {}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    env, cmd, dry = command([str(tmp_path), "--port", "8732", "--dry-run"])
    assert dry and env["HF_HUB_OFFLINE"] == env["KUDA_VLLM"] == "1"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--attention-backend") + 1] == "CUSTOM"
    assert cmd[cmd.index("--port") + 1] == "8732"
    graph = json.loads(cmd[cmd.index("--compilation-config") + 1])
    assert graph["cudagraph_mode"] == "FULL_DECODE_ONLY"
    if method:
        assert "kuda_" + method in cmd and env["KUDA_VLLM_INT4"] == "1"
        with pytest.raises(SystemExit):
            command([str(tmp_path), "--dtype", "bfloat16"])
    else:
        assert "--quantization" not in cmd and env["KUDA_VLLM_INT4"] == "0"


def test_gguf_server(tmp_path):
    path = tmp_path / "local.gguf"
    path.touch()
    for args in ([], ["--memory", "1.5"], ["--port", "0"], ["--host", "0.0.0.0"]):
        with pytest.raises(SystemExit):
            command([str(path), *args])
    _, cmd, dry = command([str(path), "--tokenizer", str(tmp_path), "--eager"])
    assert not dry and "--enforce-eager" in cmd and "--compilation-config" not in cmd
    assert cmd[cmd.index("--tokenizer") + 1] == str(tmp_path.resolve())

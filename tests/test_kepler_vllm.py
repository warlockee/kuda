"""Offline coverage. KUDA_TEST_VLLM_CPU=1 also starts the optional CPU engine."""

import json
import os

import numpy as np
import pytest
from test_kepler import Host, Model, fixture, full_prefix
from test_kepler import scalar as scalar  # noqa: PLC0414 - register the pytest fixture

from kuda.kepler.serve import command
from kuda.kepler.vllm import engine_args
from kuda.vllm_plugin import register


def test_private_server(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    weights = tmp_path / "model.gguf"
    weights.touch()
    args = [str(weights), "--config", str(tmp_path), "--dry-run"]
    env, cmd, dry = command([*args, "--port", "8012", "--context", "128"])
    assert dry and env["HF_HUB_OFFLINE"] == env["KUDA_KEPLER_VLLM"] == "1"
    assert env["KUDA_VLLM"] == "0" and env["VLLM_PLUGINS"] == "kuda"
    assert env["TRITON_DEFAULT_BACKEND"] == "cpu"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == "8012"
    assert cmd[cmd.index("--load-format") + 1] == "kuda-kepler"
    assert cmd[cmd.index("--max-num-seqs") + 1] == "1"
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "128"
    assert "--no-enable-prefix-caching" in cmd and "--no-async-scheduling" in cmd
    assert "--trust-remote-code" not in cmd
    assert json.loads(cmd[cmd.index("--model-loader-extra-config") + 1])["gguf"] == str(weights)
    _, cmd, _ = command([*args, "--uds", str(tmp_path / "new.sock")])
    assert "--uds" in cmd and "--port" not in cmd and "--host" not in cmd
    for extra in (["--device", "-1"], ["--uds", str(weights)], ["--port", "0"]):
        with pytest.raises(SystemExit):
            command([*args, *extra])
    with pytest.raises(ValueError):
        engine_args(tmp_path, weights, capacity=1)


def test_plugin_conflict(monkeypatch):
    monkeypatch.setenv("KUDA_VLLM", "1")
    monkeypatch.setenv("KUDA_KEPLER_VLLM", "1")
    with pytest.raises(RuntimeError, match="either"):
        register()


@pytest.mark.parametrize("family,mixed", [("llama", False), ("qwen2", False), ("qwen3", True)])
def test_hidden_rows(tmp_path, family, mixed, scalar):
    device = Host(scalar)
    weights = tmp_path / "model.gguf"
    tensors = fixture(weights, family, mixed)
    model = Model(weights)
    session = model.session(device, 8)
    prompt = [8, 3, 2, 5]
    before = set(device.live)
    rows = [session.step_hidden(t) for t in prompt]
    uploads = []
    upload = device.upload

    def counted(row):
        uploads.append(row.shape)
        return upload(row)

    device.upload = counted
    for i in [3, 0, 1, 3, 2]:
        expected = full_prefix(model, tensors, prompt[: i + 1])
        np.testing.assert_allclose(session.project_hidden(rows[i]), expected, atol=3e-5, rtol=4e-5)
        np.testing.assert_allclose(
            session.embedding(prompt[i]), tensors["token_embd.weight"][prompt[i]], atol=2e-6
        )
    assert len(uploads) == 3
    rows[-1].fill(0)
    np.testing.assert_array_equal(session.project_hidden(rows[-1]), np.zeros(model.vocab))
    assert len(uploads) == 4
    with pytest.raises(ValueError):
        session.embedding(model.vocab)
    with pytest.raises(ValueError):
        session.project_hidden(rows[1][:-1])
    with pytest.raises(ValueError):
        session.project_hidden(np.full_like(rows[2], np.nan))
    assert session.position == len(prompt) and set(device.live) == before


@pytest.mark.skipif(os.getenv("KUDA_TEST_VLLM_CPU") != "1", reason="optional vLLM CPU engine")
def test_engine(tmp_path, monkeypatch, scalar):
    monkeypatch.setenv("KUDA_KEPLER_VLLM", "1")
    monkeypatch.delenv("KUDA_VLLM", raising=False)
    monkeypatch.setenv("VLLM_PLUGINS", "kuda")
    monkeypatch.setenv("TRITON_DEFAULT_BACKEND", "cpu")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("VLLM_NO_USAGE_STATS", "1")
    import triton
    import vllm

    from kuda.kepler import vllm_model

    class CPUDevice(Host):
        def __init__(self, ordinal):
            assert ordinal == 0
            super().__init__(scalar)

        def close(self):
            self.live.clear()

    path = tmp_path / "mixed.gguf"
    fixture(path, "qwen3", True)
    config = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": 23,
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 128,
        "rope_theta": 8192.0,
        "rms_norm_eps": 1e-6,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    prompts = [[1, 11, 5, 4], [5, 3, 18, 12, 11, 0], [2], [1, 11, 5, 4]]
    session = Model(path).session(Host(scalar), 128)
    expected = [session.generate(ids, 6) for ids in prompts]
    assert len({tuple(row) for row in expected}) >= 3
    monkeypatch.setattr(vllm_model, "Device", CPUDevice)
    llm = vllm.LLM(**engine_args(tmp_path, path, capacity=128), skip_tokenizer_init=True)
    try:
        params = vllm.SamplingParams(
            temperature=0,
            ignore_eos=True,
            max_tokens=6,
            detokenize=False,
            logprobs=1,
            prompt_logprobs=1,
        )
        out = llm.generate(
            [{"prompt_token_ids": tokens} for tokens in prompts], params, use_tqdm=False
        )
        assert triton.runtime.driver.active.get_current_target().backend == "cpu"
        assert [list(x.outputs[0].token_ids) for x in out] == expected
        for ids, result in zip(prompts, out):
            assert len(result.prompt_logprobs) == len(ids)
            assert len(result.outputs[0].logprobs) == 6
            assert result.prompt_logprobs[0] is None
            sequence = ids + list(result.outputs[0].token_ids)
            scores = list(result.prompt_logprobs[1:]) + list(result.outputs[0].logprobs)
            session.reset()
            for i, row in enumerate(scores):
                logits = session.step(sequence[i]).astype(np.float64)
                label = sequence[i + 1]
                logp = logits[label] - np.logaddexp.reduce(logits)
                assert row[label].logprob == pytest.approx(logp, abs=2e-5)
    finally:
        llm.llm_engine.engine_core.shutdown()

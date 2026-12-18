"""Check the public GPU execution matrix independently of a CUDA installation."""

import pytest

from benchmarks import native_device as nd


@pytest.fixture
def sample():
    return nd.read(nd.DATA / "ada/Qwen3-8B-Q4_K_M-kvcc.json")


def test_ada_model_matrix():
    reports = nd.ada_matrix()
    for record in reports.values():
        result = nd.compare(record["model"])
        assert result["kuda_differences"] == []
        expected = [56, 57] if "Q4_K_M" in result["name"] else []
        assert result["llama_differences"] == expected
        for dt, runs in record["device"]["attention"].items():
            limit = 0.003 if dt == "torch.float16" else 0.02
            for run in runs:
                assert max(run["max_abs_error"].values()) <= limit
    for model, compiler in reports:
        if compiler == "kvcc":
            assert (
                reports[model, compiler]["model"]["greedy"]
                == reports[model, "nvcc"]["model"]["greedy"]
            )


@pytest.mark.parametrize("field", ["compiler", "driver_api", "evidence"])
def test_bad_identity(sample, field):
    sample[field] = False
    with pytest.raises(ValueError):
        nd.verify(sample)


def test_wrong_sm(sample):
    sample["device"]["sm"] = 86
    with pytest.raises(ValueError, match="cubin"):
        nd.verify(sample)


def test_wrong_image(sample):
    sample["cubin_sha256"]["attention"] = "0" * 64
    with pytest.raises(ValueError, match="cubin"):
        nd.verify(sample)


def test_missing_gradient_kernel(sample):
    sample["functions"]["attention"].remove("attn_bf16_dkv_64")
    with pytest.raises(ValueError, match="kernels"):
        nd.verify(sample)


@pytest.mark.parametrize("module, prefix", [("quant", "mv_5_1"), ("prefill", "mm_5_")])
def test_missing_low_bit_launch(sample, module, prefix):
    calls = sample["functions"]
    calls[module] = [name for name in calls[module] if not name.startswith(prefix)]
    with pytest.raises(ValueError, match="W5"):
        nd.verify(sample)


def test_missing_dtype(sample):
    del sample["device"]["attention"]["torch.bfloat16"]
    with pytest.raises(ValueError, match="precision"):
        nd.verify(sample)


def test_bad_error(sample):
    sample["device"]["attention"]["torch.float16"][0]["max_abs_error"]["dq"] = float("nan")
    with pytest.raises(ValueError, match="error"):
        nd.verify(sample)


@pytest.mark.parametrize("field", ["sha256", "fixture_sha256", "greedy", "top1", "nll"])
def test_wrong_model_record(sample, field):
    sample["model"][field] = sample["model"][field][1:]
    with pytest.raises(ValueError):
        nd.verify(sample)


def test_ada_operator_parity():
    import hashlib

    record = nd.read(nd.DATA / "ada-parity.json")
    names = nd.DATA.parents[2] / "toolchain/src/ops.txt"
    assert record["gpu"] == "NVIDIA GeForce RTX 4090" and record["sm"] == 89
    assert hashlib.sha256(names.read_bytes()).hexdigest() == record["sha256"]["ops.txt"]
    first, second = record["opseq"], record["canaries"]
    assert len(first) == 36 and len(second) == 50 and len(set(first + second)) == 86
    assert set(first + second) == set(names.read_text().splitlines())
    assert len(set(record["probes"])) == 6
    assert record["comparison"] == "byte-identical on the tested inputs"
    assert "92 OK, 0 FAIL, 0 SKIP, 0 UNSTABLE" in record["summary"]


@pytest.mark.parametrize("sm,name", [(70, "NVIDIA TITAN V"), (75, "NVIDIA GeForce RTX 2080")])
def test_software_bf16(sm, name):
    records = []
    for compiler in ("kvcc", "nvcc"):
        row = nd.read(nd.DATA / f"pre-ampere/sm_{sm}-{compiler}.json")
        assert nd.verify(row) is None
        assert row["compiler"] == compiler and row["device"]["sm"] == sm
        assert row["device"]["name"] == name and row["model"] is None
        assert all("bf16" not in f for f in row["functions"]["attention"])
        for dt, cases in row["device"]["attention"].items():
            limit = 0.003 if dt == "torch.float16" else 0.02
            assert max(max(case["max_abs_error"].values()) for case in cases) <= limit
        records.append(row)
    for field in ("torch", "cuda", "driver_api", "functions"):
        assert records[0][field] == records[1][field]
    row = records[0]
    row["functions"]["attention"].remove("paged_local_decode_wide_128")
    with pytest.raises(ValueError, match="kernels"):
        nd.verify(row)


def test_hybrid_model_matrix():
    runs = nd.hybrid_matrix(nd.ada_matrix())
    assert len(runs) == 4
    for (name, _), record in runs.items():
        assert record["ada_top1_differences"] == []
        assert record["ada_greedy_differences"] == []
        assert record["kuda_differences"] == []
        assert record["llama_differences"] == ([56, 57] if "Q4_K_M" in name else [])


def test_missing_hybrid_model(tmp_path):
    with pytest.raises(ValueError, match="Incomplete Volta"):
        nd.hybrid_matrix(nd.ada_matrix(), tmp_path)

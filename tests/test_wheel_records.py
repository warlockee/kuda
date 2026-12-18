"""Compare the two wheel hashes, loaded images and numerical checks from a second GPU."""

import hashlib
import zipfile

import pytest

from benchmarks.verify_targets import DATA, read, verify_device_pair, verify_torch, verify_wheels


@pytest.fixture
def pair():
    return read(DATA / "torch-devices/sm_89.json"), read(DATA / "torch.json")


def test_wheel_pair(pair):
    verify_torch(DATA / "torch.json")
    row, build = pair
    assert row["device"]["name"] == "NVIDIA GeForce RTX 4090" and row["device"]["sm"] == 89
    verify_device_pair(row, build)


@pytest.mark.parametrize("variant", ["reference", "hybrid"])
@pytest.mark.parametrize("field", ["sha256", "wheel", "libtorch_cuda_sha256"])
def test_mismatched_runtime_pair(pair, variant, field):
    row, build = pair
    row[variant][field] = "a" + row[variant][field][:-2]
    with pytest.raises(ValueError, match="wheel"):
        verify_device_pair(row, build)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("device", "suite_sha256", "stale"),
        ("device", "pytorch_git", "wrong"),
        ("device", "cuda", "13.2"),
        ("device", "sm", 90),
        ("reference_checks", "compared_tensors", 1),
        ("hybrid_checks", "forward_gradient_pairs", 191),
        ("hybrid_checks", "compared_tensors", 395),
        ("hybrid_checks", "bit_identical", 397),
    ],
)
def test_mismatched_runtime_scope(pair, section, key, value):
    row, build = pair
    row[section][key] = value
    with pytest.raises(ValueError):
        verify_device_pair(row, build)


@pytest.fixture
def archives(tmp_path):
    rows = {}
    for name in ("reference", "hybrid"):
        path = tmp_path / f"{name}.whl"
        image = name.encode() * 1000
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as wheel:
            wheel.writestr("torch/lib/libtorch_cuda.so", image)
        rows[name] = {
            "wheel": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "libtorch_cuda_sha256": hashlib.sha256(image).hexdigest(),
        }
    return tmp_path, rows


def test_archives_match(archives):
    verify_wheels(*archives)


@pytest.mark.parametrize("variant", ["reference", "hybrid"])
@pytest.mark.parametrize("field", ["sha256", "libtorch_cuda_sha256"])
def test_archive_digest(archives, variant, field):
    directory, build = archives
    build[variant][field] = "0" * 64
    with pytest.raises(ValueError, match="mismatch"):
        verify_wheels(directory, build)


def test_archive_missing_image(archives):
    directory, build = archives
    row = build["hybrid"]
    path = directory / row["wheel"]
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr("metadata", "no device library")
    row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Expected one"):
        verify_wheels(directory, build)


@pytest.mark.parametrize("filename", ["../reference.whl", "/tmp/other.whl", "missing.whl"])
def test_archive_invalid_filename(archives, filename):
    directory, build = archives
    build["reference"]["wheel"] = filename
    with pytest.raises(ValueError, match="Wheel filename|Missing"):
        verify_wheels(directory, build)


def test_equal_error_profiles():
    rows = [read(DATA / f"torch-devices/sm_{sm}.json") for sm in (70, 75, 89)]
    assert [r["device"]["sm"] for r in rows] == [70, 75, 89]
    for key in ("reference", "hybrid", "reference_checks", "hybrid_checks"):
        assert rows[0][key] == rows[1][key] == rows[2][key]
    detail = rows[0]["hybrid_checks"]["different_tensors"]
    assert {kind.split(".")[0] for group in detail.values() for kind in group} == {
        "elu",
        "gelu_erf",
    }
    assert sum(stats["count"] for group in detail.values() for stats in group.values()) == 24
    assert max(stats["max_abs"] for group in detail.values() for stats in group.values()) == 2**-16


@pytest.mark.parametrize("field, value", [("count", 2), ("count", 4), ("max_abs", float("nan"))])
def test_bad_error_detail(pair, field, value):
    row, build = pair
    row["hybrid_checks"]["different_tensors"]["torch.float32"]["elu.output"][field] = value
    with pytest.raises(ValueError, match="difference"):
        verify_device_pair(row, build)


def test_missing_error_detail(pair):
    row, build = pair
    del row["hybrid_checks"]["different_tensors"]["torch.float16"]
    with pytest.raises(ValueError, match="Incomplete differences"):
        verify_device_pair(row, build)

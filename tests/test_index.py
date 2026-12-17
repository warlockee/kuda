"""Exercise the metadata path with both gguf-py implementations used in the build."""

from struct import pack

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")


def test_separate_tokenizer(tmp_path):
    from kuda._index import ModelReader

    path = tmp_path / "model.gguf"
    writer = gguf.GGUFWriter(path, arch="qwen2")
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(["one", "", "二", "three"])
    writer.add_token_merges(["a b", "b c"])
    writer.add_token_types([1, 2, 2, 3])
    writer.add_token_scores([0.1, 0.2, 0.3, 0.4])
    writer.add_embedding_length(16)
    writer.add_array("fixture.custom", [2, 8, 9])
    matrix = np.arange(16 * 32, dtype=np.float16).reshape(32, 16)
    writer.add_tensor("test.weight", matrix)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    full = gguf.GGUFReader(path)
    lite = ModelReader(path)
    assert full.data_offset == lite.data_offset
    assert full.fields.keys() - lite.fields.keys() == {
        "tokenizer.ggml." + key for key in ("tokens", "merges", "scores", "token_type")
    }
    for name in lite.fields:
        assert full.fields[name].contents() == lite.fields[name].contents()
    (a,), (b,) = full.tensors, lite.tensors
    assert a.name == b.name and a.data_offset == b.data_offset
    np.testing.assert_equal(a.data, b.data)
    np.testing.assert_equal(matrix.ravel(), b.data.ravel())


def test_token_table_bounds():
    from kuda._index import _array_end

    g = gguf.GGUFValueType
    head = pack("<IIQ", g.ARRAY, g.STRING, 2)
    assert _array_end(head + pack("<QQ", 0, 0), 0) == len(head) + 16
    assert _array_end(pack("<IIQ", g.ARRAY, g.ARRAY, 1), 0) is None
    assert _array_end(pack("<IIQ", g.UINT32, 0, 0), 0) is None
    for bad in (
        head,
        head + pack("<QQ", 3, 0),
        head + pack("<QQ", 0, 2**31),
        pack("<IIQ", g.ARRAY, g.INT32, 3) + bytes(8),
        pack("<IIQ", g.ARRAY, g.STRING, 2**32),
    ):
        with pytest.raises(ValueError):
            _array_end(bad, 0)


def test_rank_normalization(tmp_path):
    from kuda.normalize_gguf import normalize

    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    writer = gguf.GGUFWriter(src, arch="qwen2")
    writer.add_embedding_length(16)
    matrix = np.arange(16 * 32, dtype=np.float16).reshape(1, 1, 32, 16)
    writer.add_tensor("output.weight", matrix)
    writer.add_tensor("output_norm.weight", np.ones((1, 1, 1, 16), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    original = src.read_bytes()
    assert normalize(src, dst)[0] == 2
    new = gguf.GGUFReader(dst)
    np.testing.assert_equal(new.tensors[0].data, matrix[0, 0])
    assert new.tensors[1].data.shape == (16,)
    assert src.read_bytes() == original
    with pytest.raises(FileExistsError):
        normalize(src, dst)

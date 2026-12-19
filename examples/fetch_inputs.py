"""Fetch only the requested, revision-pinned public files and checkpoints."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

MODELS = {
    "qwen7awq": ("Qwen/Qwen2.5-7B-Instruct-AWQ", "b25037543e9394b818fdfca67ab2a00ecc7dd641"),
    "qwen7gptq": ("Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", "e9c932ac1893a49ae0fc497ad6e1e86e2e39af20"),
    "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "qwen05b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "qwen05q4": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67"),
    "qwen3small": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "qwen3tokenizer": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "qwen3q4": ("Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974"),
    "qwen3q6": ("Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974"),
    "tinyllama": ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "fe8a4ea1ffedaf415f4da2f062534de366a451e6"),
    "asr": ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"),
    "tts": ("facebook/mms-tts-eng", "c71de0fe7204c83f1c10820a7d696d0b450048ba"),
    "vision": ("google/vit-base-patch16-224", "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"),
}
SAMPLES = {
    "aishell.wav": (
        "https://huggingface.co/pkufool/icefall_asr_aishell_tdnn_lstm_ctc/resolve/a04727434b5fe6444098d0bff7d28e0217888a0c/test_waves/BAC009S0764W0121.wav",
        "46dbc998c9d1d48111267c40741dd3200f2e5bcf4075f8c4c97f4451160dce50",
    ),
    "jfk.flac": (
        "https://raw.githubusercontent.com/openai/whisper/86098128c0b4f24f0e2aa2994de830614b474227/tests/jfk.flac",
        "63a4b1e4c1dc655ac70961ffbf518acd249df237e5a0152faae9a4a836949715",
    ),
    "cats.png": (
        "https://huggingface.co/datasets/huggingface/documentation-images/resolve/857a2beac871ce562d11d2c08e4891948b26c4cf/coco_sample.png",
        "cf6f3c4befa148732c7453e0de5afab00f682427435fead2d88b07a9615cdac2",
    ),
}


def sample(root, name):
    url, sha = SAMPLES[name]
    dst = root / "data" / name
    dst.parent.mkdir(exist_ok=True, parents=True)
    if dst.exists():
        data = dst.read_bytes()
    else:
        with urlopen(url, timeout=30) as r:
            data = r.read(4 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch for {name}")
    if not dst.exists():
        with dst.open("xb") as f:
            f.write(data)
    print(dst, sha)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items", nargs="+", choices=[*MODELS, "samples"])
    p.add_argument("--root", type=Path, default=Path.cwd())
    args = p.parse_args()
    for item in args.items:
        if item == "samples":
            for name in SAMPLES:
                sample(args.root, name)
        else:
            from huggingface_hub import snapshot_download

            repo, rev = MODELS[item]
            if item == "tts":
                print("facebook/mms-tts-eng weights are CC BY-NC 4.0. See the model card.")
            dest = args.root / "models" / repo.split("/")[-1]
            patterns = ["*.safetensors", "*.json", "*.txt", "*.model"]
            if item == "qwen3tokenizer":
                # vLLM's GGUF plugin also resolves the Qwen architecture from this directory.
                patterns = [
                    "config.json",
                    "generation_config.json",
                    "tokenizer*.json",
                    "vocab.json",
                    "merges.txt",
                    "*.jinja",
                ]
            elif item == "qwen05q4":
                patterns = ["qwen2.5-0.5b-instruct-q4_k_m.gguf"]
            elif item == "qwen3q4":
                patterns = ["Qwen3-8B-Q4_K_M.gguf"]
            elif item == "qwen3q6":
                patterns = ["Qwen3-8B-Q6_K.gguf"]
            snapshot_download(
                repo,
                revision=rev,
                local_dir=dest,
                allow_patterns=patterns,
            )
            print(dest, rev)


if __name__ == "__main__":
    main()

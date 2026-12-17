"""Fetch only the requested, revision-pinned public files and checkpoints."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

MODELS = {
    "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "qwen05b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "tinyllama": ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "fe8a4ea1ffedaf415f4da2f062534de366a451e6"),
    "asr": ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"),
    "tts": ("facebook/mms-tts-eng", "c71de0fe7204c83f1c10820a7d696d0b450048ba"),
    "vision": ("google/vit-base-patch16-224", "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"),
}
SAMPLES = {
    "jfk.flac": (
        "https://raw.githubusercontent.com/openai/whisper/86098128c0b4f24f0e2aa2994de830614b474227/tests/jfk.flac",
        "63a4b1e4c1dc655ac70961ffbf518acd249df237e5a0152faae9a4a836949715"),
    "cats.png": (
        "https://huggingface.co/datasets/huggingface/documentation-images/resolve/"
        "857a2beac871ce562d11d2c08e4891948b26c4cf/coco_sample.png",
        "cf6f3c4befa148732c7453e0de5afab00f682427435fead2d88b07a9615cdac2"),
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
            snapshot_download(repo, revision=rev, local_dir=dest,
                              allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model"])
            print(dest, rev)


if __name__ == "__main__":
    main()

"""Serve short local clips, text or images. This module never downloads a model."""

import argparse
import math
from pathlib import Path

import torch

from .speech import VitsSession
from .vision import ViTSession
from .whisper import WhisperSession


def read_audio(path, target_rate=16000):
    """Decode one short clip, downmix and resample before feature extraction."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    with sf.SoundFile(path) as audio:
        rate = audio.samplerate
        if not 0 < len(audio) <= 30 * rate:
            raise ValueError("Provide a nonempty clip of up to 30 s")
        x = audio.read(dtype="float32", always_2d=True).mean(axis=1)
    if not np.isfinite(x).all():
        raise ValueError("Audio contains NaN or infinity")
    if rate != target_rate:
        g = math.gcd(rate, target_rate)
        x = resample_poly(x, target_rate // g, rate // g)
    return x


class SpeechToText:
    def __init__(self, folder, *, language="en", device="cuda:0", graph=True, fa3=False):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.language = language
        self.processor = WhisperProcessor.from_pretrained(folder, local_files_only=True)
        self.model = (
            WhisperForConditionalGeneration.from_pretrained(
                folder,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.float16,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )
        self.session = WhisperSession(self.model, language, graph=graph, fa3=fa3)

    def prepare(self, audio):
        if audio.ndim != 1 or not 0 < len(audio) <= 480000:
            raise ValueError("Expected mono 16 kHz audio, at most 30 s")
        x = self.processor(
            audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        return x.input_features.to(self.model.device, torch.float16), x.attention_mask.to(
            self.model.device
        )

    def decode(self, ids):
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    @torch.inference_mode()
    def __call__(self, audio):
        features, _ = self.prepare(audio)
        return self.decode(self.session.generate(features))


class TextToSpeech:
    def __init__(self, folder, *, device="cuda:0", graph=False):
        from transformers import AutoTokenizer, VitsModel

        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = (
            VitsModel.from_pretrained(
                folder, local_files_only=True, use_safetensors=True, dtype=torch.float32
            )
            .to(device)
            .eval()
        )
        self.rate = self.model.config.sampling_rate
        self.session = VitsSession(self.model, graph=graph)

    def prepare(self, text):
        if not text.strip():
            raise ValueError("A nonempty utterance is required")
        return self.tokenizer(text, return_tensors="pt").input_ids.to(self.model.device)

    def __call__(self, text):
        return self.session(self.prepare(text))[0].cpu().numpy()


class ClassifyImage:
    def __init__(self, folder, *, device="cuda:0", graph=True):
        from transformers import ViTForImageClassification, ViTImageProcessor

        self.processor = ViTImageProcessor.from_pretrained(folder, local_files_only=True)
        self.model = (
            ViTForImageClassification.from_pretrained(
                folder,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.float16,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )
        self.session = ViTSession(self.model, graph=graph)

    def prepare(self, image):
        x = self.processor(images=image.convert("RGB"), return_tensors="pt")
        return x.pixel_values.to(self.model.device, torch.float16)

    def label(self, logits):
        return self.model.config.id2label[logits.argmax(-1).item()]

    def __call__(self, image):
        return self.label(self.session(self.prepare(image)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("asr", "tts", "vision"))
    parser.add_argument("folder", type=Path, help="Local Transformers model folder")
    parser.add_argument("input", help="Local audio or image path, or text to synthesize")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--language", default="en", help="Two-letter Whisper language code")
    parser.add_argument("--output", type=Path, help="WAV path for TTS")
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--fa3", action="store_true", help="Use KUDA FA3 in the Whisper encoder")
    args = parser.parse_args()
    if args.fa3 and args.task != "asr":
        parser.error("--fa3 is available for asr only")
    kw = {"device": args.device, "graph": args.task != "tts" if args.graph is None else args.graph}
    if args.task == "asr":
        pipe = SpeechToText(args.folder, language=args.language, fa3=args.fa3, **kw)
        print(pipe(read_audio(args.input)))
    elif args.task == "vision":
        from PIL import Image

        pipe = ClassifyImage(args.folder, **kw)
        with Image.open(args.input) as image:
            print(pipe(image))
    else:
        import soundfile as sf

        if args.output is None or args.output.suffix.lower() != ".wav" or args.output.exists():
            parser.error("Pass a new WAV file with --output")
        pipe = TextToSpeech(args.folder, **kw)
        torch.manual_seed(args.seed)
        signal = pipe(args.input)
        sf.write(args.output, signal, pipe.rate)
        print(f"{args.output} ({len(signal) / pipe.rate:.3f} s)")


if __name__ == "__main__":
    main()

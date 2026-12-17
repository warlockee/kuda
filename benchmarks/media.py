"""Media benchmarks from local assets. Input I/O, model load and conversion are excluded."""

import argparse
import gc
import json
import re
import statistics
import time
from pathlib import Path

import torch
from PIL import Image

from kuda.media import ClassifyImage, SpeechToText, TextToSpeech, read_audio
from kuda.vision import ViTSession

UTTERANCE = "This is a test of local speech synthesis."
# Transcript used for normalized word error on the 11 s public-domain speech.
REFERENCE = (
    "And so my fellow Americans, ask not what your country can do for you, "
    "ask what you can do for your country."
)


def words(s):
    return re.findall(r"[a-z]+", s.lower())


def errors(ref, hyp, language="en"):
    if language == "zh":
        a, b = (re.findall(r"[\u3400-\u9fff]", s) for s in (ref, hyp))
    else:
        a, b = words(ref), words(hyp)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    if language == "zh":
        return {"errors": prev[-1], "characters": len(a), "cer": prev[-1] / len(a)}
    return {"errors": prev[-1], "words": len(a), "wer": prev[-1] / len(a)}


def measure(fn, args, *, duration=None, seed=None):
    times = []
    for _ in range(args.warmup + args.reps):
        if seed is not None:
            torch.manual_seed(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        times.append(round((time.perf_counter() - start) * 1000, 4))
    q1, median, q3 = statistics.quantiles(times[args.warmup :], n=4, method="inclusive")
    values = {
        "first_call_ms": times[0],
        "warm_ms": times[args.warmup :],
        "median_ms": median,
        "p25_ms": q1,
        "p75_ms": q3,
    }
    if duration:
        values["rtf"] = median / 1000 / duration
    return values, result


def asr(args, language="en"):
    sample = "aishell.wav" if language == "zh" else "jfk.flac"
    reference = "甚至出现交易几乎停滞的情况" if language == "zh" else REFERENCE
    audio = read_audio(args.root / "data" / sample)
    t = len(audio) / 16000
    pipe = SpeechToText(args.root / "models/whisper-small", language=language)
    mel, mask = pipe.prepare(audio)

    def generate(features, attention):
        return pipe.model.generate(
            input_features=features,
            attention_mask=attention,
            language=language,
            task="transcribe",
            num_beams=1,
            do_sample=False,
            max_new_tokens=96,
            return_timestamps=False,
        )

    timing = {}
    timing["hf_model"], base = measure(lambda: generate(mel, mask), args, duration=t)
    timing["kuda_model"], ours = measure(lambda: pipe.session.generate(mel), args, duration=t)
    timing["hf_waveform_to_text"], normal = measure(
        lambda: pipe.decode(generate(*pipe.prepare(audio))), args, duration=t
    )
    timing["kuda_waveform_to_text"], result = measure(lambda: pipe(audio), args, duration=t)
    if pipe.decode(base) != normal or pipe.decode(ours) != result:
        raise AssertionError("Audio preprocessing changed transcription")
    check = {
        "hf": errors(reference, normal, language),
        "kuda": errors(reference, result, language),
        "equal_ids": torch.equal(ours, base),
        "output_tokens": ours.numel(),
        "kuda_encoder_layers": pipe.session.encoder_calls,
    }
    if check["kuda"]["errors"] or not check["equal_ids"]:
        raise AssertionError(check)
    if args.ct2:
        from faster_whisper import WhisperModel

        ct = WhisperModel(
            str(args.root / "models/whisper-small-ct2"),
            device="cuda",
            device_index=0,
            compute_type="float16",
            cpu_threads=2,
            local_files_only=True,
        )

        def run_ct():
            segments, _ = ct.transcribe(
                audio,
                language=language,
                task="transcribe",
                vad_filter=False,
                beam_size=1,
                best_of=1,
                condition_on_previous_text=False,
                temperature=0.0,
                without_timestamps=True,
                max_new_tokens=96,
            )
            return "".join(s.text for s in segments).strip()

        timing["faster_whisper_waveform_to_text"], text = measure(run_ct, args, duration=t)
        check["faster_whisper"] = errors(reference, text, language)
    return {"audio_seconds": t, "quality": check, "timing": timing}


def tts(args):
    pipe = TextToSpeech(args.root / "models/mms-tts-eng", graph=True)
    ids = pipe.prepare(UTTERANCE)
    from kuda.speech import VitsSession

    eager = VitsSession(pipe.model, graph=False)
    torch.manual_seed(99)
    ref = pipe.model(ids).waveform
    duration = ref.size(-1) / pipe.rate
    timing = {}
    quality = {}
    for name, func in (
        ("hf_model", lambda: pipe.model(ids).waveform),
        ("kuda_eager_model", lambda: eager(ids)),
        ("kuda_graph_model", lambda: pipe.session(ids)),
        ("hf_text_to_pcm", lambda: pipe.model(pipe.prepare(UTTERANCE)).waveform[0].cpu().numpy()),
        ("kuda_eager_text_to_pcm", lambda: eager(pipe.prepare(UTTERANCE))[0].cpu().numpy()),
        ("kuda_graph_text_to_pcm", lambda: pipe(UTTERANCE)),
    ):
        timing[name], wav = measure(func, args, duration=duration, seed=99)
        x = torch.as_tensor(wav, device=ref.device).view_as(ref)
        if not torch.isfinite(x).all() or x.square().mean().sqrt().item() < 1e-4:
            raise AssertionError("Invalid speech")
        quality[name] = {
            "max_abs_error": (x - ref).abs().max().item(),
            "cosine": torch.nn.functional.cosine_similarity(x, ref).item(),
        }
        if quality[name]["cosine"] < 0.999:
            raise AssertionError(quality)
    # Check a second input and transcribe it with the same local ASR engine.
    rec = SpeechToText(args.root / "models/whisper-small")
    check = []
    for sentence in (UTTERANCE, "Your order has been shipped."):
        torch.manual_seed(99)
        signal = pipe(sentence)
        text = rec(signal)
        score = errors(sentence, text)
        if score["errors"]:
            raise AssertionError((sentence, text, score))
        check.append(dict(samples=len(signal), text=sentence, **score))
    return {
        "sample_rate": pipe.rate,
        "audio_seconds": duration,
        "timing": timing,
        "quality": quality,
        "round_trip": check,
    }


def vision(args):
    image = Image.open(args.root / "data/cats.png").convert("RGB")
    pipe = ClassifyImage(args.root / "models/vit-base-patch16-224")
    x = pipe.prepare(image)
    sdpa = ViTSession(pipe.model, native=False)
    timing = {}
    timing["hf_model"], ref = measure(lambda: pipe.model(x).logits, args)
    timing["hf_graph_model"], base = measure(lambda: sdpa(x), args)
    timing["kuda_graph_model"], out = measure(lambda: pipe.session(x), args)
    timing["hf_image_to_label"], a = measure(
        lambda: pipe.label(pipe.model(pipe.prepare(image)).logits), args
    )
    timing["hf_graph_image_to_label"], b = measure(
        lambda: pipe.label(sdpa(pipe.prepare(image))), args
    )
    timing["kuda_graph_image_to_label"], c = measure(lambda: pipe(image), args)
    assert a == b == c == pipe.label(base) == pipe.label(ref) == pipe.label(out)
    cosine = torch.nn.functional.cosine_similarity(out.float(), ref.float()).item()
    if cosine < 0.999:
        raise AssertionError("Numerical mismatch")
    # A graph must respond to a new image even if the input shape stays the same.
    flipped = pipe.prepare(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    torch.testing.assert_close(
        pipe.session(flipped).float(), pipe.model(flipped).logits.float(), atol=0.01, rtol=0.005
    )
    return {
        "label": c,
        "max_abs_error": (out - ref).abs().max().item(),
        "cosine": cosine,
        "kuda_layers": pipe.session.calls,
        "timing": timing,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument(
        "--tasks",
        nargs="+",
        choices=["asr", "asr_zh", "tts", "vision"],
        default=["asr", "tts", "vision"],
    )
    p.add_argument(
        "--ct2", action="store_true", help="Also compare a locally converted faster-whisper model"
    )
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--reps", type=int, default=11)
    args = p.parse_args()
    if args.warmup < 1 or args.reps < 2:
        p.error("Use at least one warmup and two repetitions")
    out = {"device": torch.cuda.get_device_name(0), "warmup": args.warmup, "reps": args.reps}
    for task in args.tasks:
        out[task] = {"asr": asr, "asr_zh": lambda a: asr(a, "zh"), "tts": tts, "vision": vision}[
            task
        ](args)
        gc.collect()
        torch.cuda.empty_cache()
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

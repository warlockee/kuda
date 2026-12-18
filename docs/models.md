# Local inference recipes

[Installation](build.md) · [Supported operators](operators.md) · [Model sources](sources.md) · [Measurement protocol](../benchmarks/README.md)

## Independent Qwen3.5 prompts

Use the dense text decoder with the two [pinned pairs](sources.md#checkpoints). The download command checks the size and SHA-256 of both files and refuses to replace an existing incorrect file. With `--offline` it performs only the local checks.

```bash
python examples/qwen35_inputs.py 0.8B
q=models/Qwen3.5-0.8B-GGUF
python -m kuda.qwen35 "$q/Qwen3.5-0.8B-Q4_0.gguf" --tokenizer "$q/tokenizer.json" --router
python examples/qwen35_inputs.py 9B
q=models/Qwen3.5-9B-GGUF
python -m kuda.qwen35 "$q/Qwen3.5-9B-Q4_K_M.gguf" --tokenizer "$q/tokenizer.json" \
  --interactive --adaptive --max-new-tokens 256
```

Enter one independent prompt per line and use `/quit` to exit. The model stays resident. The generation prompt is plain text with thinking disabled. The router keeps three fixed examples and independently evaluates a billing, technical support or sales ticket. Its three scores are a restricted softmax. Evaluate decisions on your own examples before using them. For a single prompt use `--prompt TEXT` instead of `--interactive`. See [the routing comparison](../benchmarks/QWEN35.md) and the [local pilot](../deploy/README.md#evaluate-a-routing-target).

## Inputs and formats

Run the following commands inside the checkout, in an environment with the `models`, `gguf` and `media` extras. The explicit download steps are `examples/fetch_inputs.py` and `examples/qwen35_inputs.py`. It requests pinned files with no remote model code. It stores weights under `models/` and sample media under `data/`. Use `--root` to select another working directory for data.

| Name | Payload |
| --- | --- |
| `qwen3tokenizer`, `qwen3q4`, `qwen3q6` | Tokenizer from Qwen3-8B and single-file Q4_K_M or Q6_K from the official GGUF repository |
| `qwen05q4` | Single-file Qwen2.5-0.5B-Instruct Q4_K_M with mixed Q5_0, Q8_0, Q4_K and Q6_K matrices. Use `qwen05b` for the tokenizer. |
| `qwen05b`, `qwen7b`, `qwen3small` | Qwen2.5-0.5B-Instruct, Qwen2.5-7B-Instruct and Qwen3-0.6B safetensors |
| `qwen7awq`, `qwen7gptq` | Qwen2.5-7B-Instruct AWQ GEMM and GPTQ INT4, group size 128 |
| `tinyllama` | TinyLlama-1.1B-Chat-v1.0 |
| `asr`, `tts`, `vision` | Whisper small, MMS-TTS English, ViT base patch16 at 224 pixels |
| `samples` | Two short speech samples and a COCO image. Each file is checked against a SHA-256 digest. |

Use trusted local files and the tokenizer matched to the checkpoint. The loader supports GGUF tensor types F32, F16, BF16, Q4_0, Q4_K, Q5_0, Q5_K, Q6_K and Q8_0. A GGUF name such as `Q4_K_M` describes a mixture of tensor formats. For instance, the [official 0.5B file](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) contains 133 Q5_0 tensors. Q5_K uses a separate compact format with 256-value groups. The [dense Qwen3.5 decoder](../benchmarks/QWEN35.md) uses it in the pinned 9B file. Some quantization presets and architectures require operators this implementation does not provide. The GGUF path repacks each matrix on the GPU and preserves the original quantization levels. The safetensors path can load FP16 projections or apply the project's native symmetric quantizer with `bits=4`, `5`, `6` or `8`. This last choice changes model weights. Do not compare it with a different GGUF quantizer as if they used identical weights.

For GGUF input, KUDA's [model-only reader](../src/kuda/_index.py) skips the flat token, merge, score and type arrays used by the embedded tokenizer. This avoids allocating hundreds of thousands of Python objects when a separate tokenizer is already in use. All tensor offsets, types and shapes still come from gguf-py. To read those tokenizer arrays directly use `gguf.GGUFReader`. Use the pinned gguf-py release, as the adapter calls a version-specific metadata reader.

The decoder implements dense Qwen2/2.5, Qwen3 and compatible full-rotary Llama variants. It handles Qwen3 per-head Q/K RMSNorm and head dimensions different from `hidden_size / num_attention_heads`. It restores the rotary layout of Llama GGUF tensors. Verify the specific configuration before assuming support for other models in a family. MoE, sliding-window attention, rescaled rotary embeddings, arbitrary token templates, padding masks and training of the decoder are outside this implementation.

## Reuse a session

A new CLI process pays for loading, repacking and graph creation. Keep a model and session alive to observe steady-state latency. The Qwen console streams decoded text, treats each input line as an independent request and reuses the same weights and KV allocation. It reads local files and does not run a network service.

```bash
python -m kuda.console models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf \
  --tokenizer models/Qwen3-8B --capacity 2048 --max-new-tokens 192
```

Try `/route I was charged twice.` or `/semantic The application crashes on launch.` to classify a message, and `/quit` to exit. Other lines use greedy decoding. Both the prompt and generated tokens count toward capacity. For use from Python, create one session and call it on successive inputs.

```python
from pathlib import Path
import torch
from tokenizers import Tokenizer
from kuda import Decoder, preload
from kuda.generate import encode
from kuda.routing import route

root = Path("models")
tok = Tokenizer.from_file(str(root / "Qwen3-8B/tokenizer.json"))
preload("cuda:0")
model = Decoder.load(root / "Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf", device="cuda:0")
session = model.session(capacity=512, graph=True)
print(route(session, tok, "My charge appears twice."))

prompt = encode(tok, "What is the capital of France? Reply with one word.")
tokens = torch.tensor([prompt], device=session.device)
logits = session.prefill(tokens)
generated = []
for _ in range(12):
    next_id = logits.argmax(-1)
    token = next_id.item()
    if token in (tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")):
        break
    generated.append(token)
    logits = session.step(next_id)
print(tok.decode(generated))
```

`session.prefill` resets the active sequence length and returns the logits of the last prompt token. `step` consumes one token per sequence. Its default output is safe to retain across calls. `copy=False` can return graph storage that the next replay overwrites. `extend` checks one to four proposed tokens at once and `rewind` restores a populated prefix. Unused cache rows are masked. Use one session per independent request stream. Sessions are mutable and must not be used concurrently.

With `batch=1..4`, all sequences must have equal length. `generate` supports stopping by token ID only for batch one. The cache uses approximately `2 × layers × batch × KV heads × capacity × head width × 2` bytes of FP16 data. Leave space for activations, graph memory pools, CUDA libraries and the display. `prefill_graph=True` caches one prompt shape. It can reduce latency on repeated lengths and requires recapture after a length change. It is off by default. Decode graphs are enabled by default. Use `graph=False` for debugging.

The router compares the logits of A, B and C in one prompt pass. Pass `semantic=True` to use word labels instead. Its returned softmax is restricted to the three candidate tokens. It is not a calibrated confidence estimate. The example is intended for evaluation with your own labels, prompts and held-out traffic.

## Smaller draft, target verification and Llama

```bash
python examples/fetch_inputs.py qwen05b qwen7b
python -m kuda.generate models/Qwen2.5-0.5B-Instruct --prompt 'Write a Python square function.'
python -m kuda.generate models/Qwen2.5-7B-Instruct --bits 4 --max-new-tokens 48
```

To reproduce the GGUF used in the experiments, follow [the conversion recipe](../benchmarks/README.md). For greedy draft verification use a target and draft with **identical tokenizers**. The example checks their SHA-256 digests, compares the full generated sequence against greedy decoding and includes the draft's prefill cost.

```bash
python examples/draft.py gguf/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  models/Qwen2.5-0.5B-Instruct --tokenizer models/Qwen2.5-7B-Instruct/tokenizer.json --lookahead 2
```

Reserve prompt length plus output length plus lookahead in both caches. Verification can be slower than plain decoding on one GPU. Acceptance depends on the prompt and model pair. Multi-token and single-token floating-point reductions can differ near ties. Check agreement before using the technique in a new setting.

For Llama choose a compatible tokenizer and template. The default Qwen template is inappropriate here. This example sends plain completion text.

```bash
python examples/fetch_inputs.py tinyllama
python -m kuda.generate models/TinyLlama-1.1B-Chat-v1.0 --raw --prompt 'The capital of France is'
```

## Full precision weights across two GPUs

The 7B FP16 example uses 17 transformer blocks on a 12 GB TITAN V and 11 on an 8 GB RTX 2080. The embedding and output head stay on the first device. The card order must match the local CUDA enumeration. This is sequential layer placement. Both devices have separate KV caches and graph captures. Hidden states cross devices between the two stages and return for the output head. CUDA may stage a copy through the host if peer access is unavailable.

```bash
python -m kuda.build --arch 70,75
python examples/dual_gpu.py models/Qwen2.5-7B-Instruct \
  --tokenizer models/Qwen2.5-7B-Instruct/tokenizer.json --cut 17
python -m kuda.generate models/Qwen2.5-7B-Instruct --split 17 cuda:1 \
  --prompt 'What is the capital of France? Reply with one word.'
```

The split is a capacity option. It does not combine the memory into a single allocation or promise higher throughput. Ensure both devices have sufficient free memory. For cross-device correctness checks use `examples/dual_gpu.py` on the 0.5B model with `--cut 12 --compare-single`.

## Speech and vision

```python
from kuda.media import SpeechToText, TextToSpeech, ClassifyImage, read_audio
from PIL import Image

asr = SpeechToText("models/whisper-small", language="zh")
print(asr(read_audio("data/aishell.wav")))
vision = ClassifyImage("models/vit-base-patch16-224")
with Image.open("data/cats.png") as image:
    print(vision(image))
tts = TextToSpeech("models/mms-tts-eng", graph=False)
pcm = tts("This is a test of local speech synthesis.")
print(tts.rate, len(pcm))
```

The ASR adapter accepts a single mono, 16 kHz waveform up to 30 seconds. `read_audio` downmixes and resamples when necessary. Generation is greedy with an explicit language, no timestamps or VAD and a default 96-token output cap. These are short-clip timings. For longer recordings segment the source and evaluate boundary handling separately.

The VITS path uses FP32 single-speaker inference, an inverse ten-bin duration spline, fused WaveNet gates and frame-index expansion. Use `--graph` for repeated shapes. For changing text lengths, frame counts and random seeds the graph may recapture. Follow [the model's noncommercial license](https://huggingface.co/facebook/mms-tts-eng). The ViT adapter intercepts each attention call and checks that every layer used its expected backend. CPU preprocessing is separate from the model-only measurement.

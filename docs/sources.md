# Provenance and redistribution

## Source code

- The Linux port includes portions of [EwokOS KUDA](https://github.com/MisaZhu/ewokos.projects/tree/0505a5c926c9fe1fbe1e385238653e50e0fab3a8/kuda) at revision `0505a5c926c9fe1fbe1e385238653e50e0fab3a8`. See [the toolchain notice](../toolchain/NOTICE), [the root notice](../NOTICE) and [Apache-2.0](../LICENSE).
- The Python operators use a driver bridge and their own CUDA implementations. The [FlashAttention paper](https://arxiv.org/abs/2205.14135) describes the tiled attention algorithm. The separate [upstream FlashAttention project](https://github.com/Dao-AILab/flash-attention) is not a build dependency.
- The Python compatibility adapters follow a subset of the upstream [FlashAttention interfaces](https://github.com/Dao-AILab/flash-attention). The [FA3 design](https://tridao.me/blog/2024/flash3/) explains the Hopper-specific implementation. The [NVIDIA capability list](https://developer.nvidia.com/cuda/gpus) identifies the different Ampere targets.
- The opt-in plugin uses the [vLLM attention registry](https://docs.vllm.ai/en/latest/api/vllm/v1/attention/backends/registry/). GPU measurements use [vLLM v0.19.1](https://github.com/vllm-project/vllm/tree/v0.19.1) and [1Cat-vLLM v1.6.1](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.1). [Engine setup](serving.md) lists package versions. Users install the engine separately.
- The [PyTorch sources and dependency lists](../pytorch-volta/SOURCES.md) are pinned separately. [Transformers 4.57.6](https://github.com/huggingface/transformers/tree/v4.57.6) provides local checkpoint loaders, tokenizers and the baseline models for the integration tests.
- The benchmark driver targets [llama.cpp at f48d38c](https://github.com/ggml-org/llama.cpp/tree/f48d38cc2985ac28cab5e6414623ddaedcee496d). The GGUF reference decoder and conversion tool come from that checkout. [CTranslate2](https://opennmt.net/CTranslate2/quantization.html) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper) provide the separate speech comparison.
- The toolchain installer obtains NVIDIA and LLVM components from [a locked list of files](../toolchain/dependencies.json). Review [NVIDIA's CUDA terms](https://docs.nvidia.com/cuda/eula/index.html) and the license accompanying each component before use. No third-party toolchain archives, driver libraries or PyTorch wheels are bundled in the repository.

## Checkpoints

[The download script](../examples/fetch_inputs.py) records the exact revisions. Users obtain the selected files separately. The project license covers repository code. Each checkpoint has its own terms. Review the cards before using, fine-tuning or deploying the models.

| Use | Model cards |
| --- | --- |
| Qwen3.5-0.8B text | [ggml-org Q4_0](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/tree/1c0b5292de5ccd62235595d1557c0d70d46c3d9d) and [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) |
| Qwen3.5-9B text | [Unsloth Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5) and [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) |
| Small, full and draft Qwen2.5 | [0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [7B Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| Qwen2.5-7B INT4 serving | [AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/tree/b25037543e9394b818fdfca67ab2a00ecc7dd641) and [GPTQ-Int4](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4/tree/e9c932ac1893a49ae0fc497ad6e1e86e2e39af20) |
| Qwen3 | [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [8B tokenizer](https://huggingface.co/Qwen/Qwen3-8B) and [official 8B GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF) |
| Llama layout checks | [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) |
| Speech recognition | [Whisper small](https://huggingface.co/openai/whisper-small) |
| Speech synthesis | [MMS-TTS English](https://huggingface.co/facebook/mms-tts-eng) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep the noncommercial restriction in mind when choosing a deployment model. |
| Image classification | [ViT base patch16 224](https://huggingface.co/google/vit-base-patch16-224) |

## Evaluation inputs

- The English clip is the [JFK speech sample in the Whisper tests](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/tests/jfk.flac).
- The Mandarin example is [BAC009S0764W0121 from the icefall test waves](https://huggingface.co/pkufool/icefall_asr_aishell_tdnn_lstm_ctc/tree/a04727434b5fe6444098d0bff7d28e0217888a0c/test_waves), drawn from [AISHELL-1](https://www.openslr.org/33/).
- The cat image is the [COCO example on the Hugging Face documentation dataset](https://huggingface.co/datasets/huggingface/documentation-images/blob/857a2beac871ce562d11d2c08e4891948b26c4cf/coco_sample.png).
- The code-completion fixture, routing requests and short synthesis prompts in this repository were written for these tests. The benchmark includes aggregate timings, numerical checks and the token IDs used for agreement testing. No audio, images or model files are committed.

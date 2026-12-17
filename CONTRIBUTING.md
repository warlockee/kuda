# Contributing

Start with [the setup guide](docs/build.md). Reproduce a bug on a small input and include the GPU model, compute capability, CUDA toolkit, PyTorch version and compiler path in the report. Remove user names, tokens, machine identifiers, private paths, private inputs and nonredistributable files.

## Before submitting a change

```bash
python -m pip install ".[test,models,gguf]" ruff
python -m kuda.build --arch native --jobs 4
python -m kuda.doctor
python -m pytest -q tests
python -m ruff check src/kuda examples benchmarks tests
python -m ruff format --check src/kuda examples benchmarks tests
```

Compile just the native targets available on your system and hide other devices when running tests. Check the collected tests and skip counts. A machine without a supported GPU can run the report tooling, but a skipped CUDA test is not evidence of GPU correctness.

- Compare kernel changes with an independent numerical reference. Include non-aligned inputs, tail dimensions and out-of-range cache positions where applicable. Preserve existing tolerances unless a measured error analysis justifies a change.
- Keep Python inference calls free of downloads and compiler invocations. Honor device, stream and dtype boundaries. Check CUDA graph capture and changing inputs between replays.
- Include the original and updated commands for performance changes. Report inputs, precision, model hashes, time boundary, warmups, repetitions, median, variation and output agreement. Include regressions and failed assumptions.
- Keep dependencies in the installer or optional Python extras. Preserve attribution on adapted sources. Do not commit downloaded model files, compiled cubins, vendor libraries or build directories.
- For changes to the compiler suite use `kuda-check --all --full`. For inference code, check both NVCC and `kvcc` when available. State clearly which configurations you tested.

For tests involving GGUF, speech and vision, see [the measurement instructions](benchmarks/README.md). Source and sample provenance are recorded in [the credits](docs/sources.md).

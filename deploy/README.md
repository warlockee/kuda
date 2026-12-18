# Local qualification for one workstation

Start with an existing Linux GPU setup and a reviewed KUDA checkout. Run the [build and numerical checks](../docs/build.md) before testing a model. The tools below have separate roles.

| Question | Command | What counts as evidence |
| --- | --- | --- |
| Which NVIDIA devices and package versions are present? | `python -m kuda.probe` | Small hardware inventory, no model claim |
| Do the GPU operators run? | `python -m kuda.doctor --full` | Actual CUDA forward, gradient, paged attention and linear checks |
| Does the selected device run in a local container? | `python deploy/container.py check …` | Matching UUID, one visible CUDA device and passing numerical tests |
| Does the exact model run? | `python deploy/container.py smoke …` | Verified hashes and three independent completions, including a repeated prompt |
| Would a routing change be worthwhile? | [Local paired evaluation](#evaluate-a-routing-target) | Unique tickets, correct decisions and both per-process P95 limits |
| Does a particular vLLM AWQ configuration work? | [Separate environment and launcher](../docs/serving.md#replay-the-titan-v-awq-check) | Explicit AWQ refusal, plugin execution and token trace |

The [local container record](../benchmarks/results/targets/qwen35/containers.json) covers a TITAN V and an RTX 2080 on the same WSL2 workstation. Each process saw its selected CUDA device and passed 474 numerical tests without skips. Serial 9B checks returned Paris, 42 and Paris on each GPU. Both 0.8B and tiled 9B routed three Chinese requests on the TITAN V. A separate 0.8B process answered a geography question on the RTX 2080. These checks cover this build and host only. The recorded image digest identifies a local build. There is no corresponding public registry tag.

## Start without installing PyTorch

On a prospective workstation with Python 3.10 or newer, run `python src/kuda/probe.py`. For a new local JSON file use `--output inventory.json`. It asks `nvidia-smi` for physical GPU name, driver version, compute capability and installed memory. The report also lists OS family, CPU architecture, Python and a small set of package versions. It does not ask for a serial number, UUID, machine name, account, IP address, prompts or model paths. Inspect the result locally before sharing. Physical inventory can differ from the CUDA devices available to the calling process. Exit code 2 means the inventory was unavailable or no listed target was found.

## Run the local Docker check

The local template targets Ubuntu 24.04 x86-64, CPython 3.12 and a trusted NVIDIA installation. Use a dedicated, working Python environment with the KUDA build, GGUF, model and test dependencies. The local Docker daemon must already support GPU containers. The public, digest-pinned Ubuntu base may require a first pull. There is no registry push. The image contains the KUDA source, tests, small launchers and notices. The GPU runtime, compiler output and model stay outside it.

```bash
# From the repository root with an active, tested runtime.
python -m kuda.probe
python -m kuda.doctor --full
python deploy/container.py build
umask 077
private=$(mktemp -d /dev/shm/kuda-private.XXXXXXXX)
python deploy/stage.py "$private/runtime" --with-tests
python deploy/container.py check --runtime "$private/runtime" --gpus 0 --full
python deploy/container.py tests --runtime "$private/runtime" --gpus 0
```

Staging needs 7 GiB of free space in this setup. Use a private Linux directory with execution and bind mounts enabled. If `/dev/shm` is too small, mounted noexec or unavailable to Docker, choose a suitable private path. For the basic check and model examples, the test dependencies are optional. Keep the path while testing. A tmpfs directory disappears when its Linux instance stops. Staging runs `ldd` on trusted, installed libraries and copies a selected runtime to a private directory. Never stage unknown binaries, share this directory or publish an image with those files. Review the [licenses and model sources](../docs/sources.md) before considering any distribution.

For a host with two tested GPUs, build the corresponding cubins before staging. Choose indices from `nvidia-smi`. Each child checks its own device. On Windows hosts running Docker Desktop, perform these steps in the integrated Ubuntu distribution.

```bash
python deploy/container.py check --runtime "$private/runtime" --gpus 0,1 --parallel --full
python deploy/container.py tests --runtime "$private/runtime" --gpus 0,1 --parallel
```

The tests mode runs the numerical test modules named in [container.py](container.py) with pytest plugin auto-loading disabled. Skips and failures make the command fail. Run `python -m pytest -q tests` from the checkout as well to include CPU evidence, host tooling and optional integration checks. Do not benchmark devices concurrently. On systems with limited power or cooling, omit `--parallel`.

```bash
# Download only the variants you intend to try. The files are checked again at run time.
python examples/qwen35_inputs.py 0.8B
python examples/qwen35_inputs.py 9B
python deploy/container.py smoke --variant 9B --runtime "$private/runtime" --models models --gpus 0
printf '%s\n' 'I was charged twice.' 'The app freezes on login.' | \
  python deploy/container.py route --variant 0.8B --runtime "$private/runtime" --models models --gpus 0
printf '%s\n' 'What is the capital of France? Only give the name.' | \
  python deploy/container.py ask --variant 9B --runtime "$private/runtime" --models models --gpus 0
```

Each input line is independent. The example uses one resident model and serial execution. `ask` limits output to 64 tokens. `route` scores three candidates. A normalized score is not a calibrated probability. Keep consequential decisions under human review. A long suffix falls back to ordinary cached execution. Inputs with control tokens and over-capacity prompts are rejected.

### Scope of isolation

* Build input comes from a source allowlist assembled in memory. Use a reviewed checkout. Rebuild after input changes. Refresh the staged runtime after changing Python, PyTorch, kernels or compilers. The launch command rechecks staged files against the local manifest before starting. A checksum can catch accidental changes. It cannot authenticate a malicious source.
* The process runs with the local non-root UID and GID, no external network, no extra Linux capabilities, no new privileges and a read-only root filesystem. It can write temporary data in memory. The runtime and the two model files are read-only mounts. No home directory, credential, repository, SSH agent or Docker socket is mounted.
* The host passes `--gpus device=…` and `CUDA_VISIBLE_DEVICES` by UUID. PyTorch must see exactly one CUDA device with a matching UUID. On WSL2, NVML and `nvidia-smi` can still enumerate both physical devices. Treat this as local device selection. It provides no tenant boundary. The engine and driver are trusted.
* The [runner notes](TRUSTED_RUNNER.md) cover supervised testing with a reviewed commit. These commands never register an unattended runner or modify GitHub settings.

## Evaluate a routing target

These two examples replay the checked-in [TITAN V routing traces](../benchmarks/QWEN35.md) with the Python standard library. Both use the same illustrative thresholds. They demonstrate how a fast model can fail the accuracy requirement. Choose thresholds from your own operational requirements **before** collecting new data.

```bash
python benchmarks/pilot.py --recorded --variant 9B --min-accuracy 95 --p95-ms 35 --out local/demo-9b
python benchmarks/pilot.py --recorded --variant 0.8B --min-accuracy 95 --p95-ms 35 --out local/demo-small
```

Open `report.html` in a browser. Select 中文 for Chinese. The companion `summary.json` contains the same figures. Neither file loads third-party resources. Each output directory must be new. Changing the example P95 target to 50 ms for 9B illustrates a case where the existing baseline already meets the requirement.

For a fresh evaluation, use a private UTF-8 JSONL file with exactly two fields per line. Select at most 256 different plain-text tickets. Include all three labels, and use realistic examples with known outcomes. Avoid sensitive data. The three toy examples below only illustrate the schema.

```jsonl
{"label":"BILLING","text":"The same order was charged twice."}
{"label":"TECH","text":"客户端更新后无法启动。"}
{"label":"SALES","text":"Can you quote an annual plan for 40 people?"}
```

Build the [standalone llama.cpp baseline](../benchmarks/QWEN35.md#build-the-independent-baseline) for the selected GPU. Prepare the same tokenizer and model with `examples/qwen35_inputs.py`. Use the private directory, not a path tracked by Git. For WSL2 with a driver under `/usr/lib/wsl/lib` append `--library-dir /usr/lib/wsl/lib`. Without `--tickets` the live evaluation uses the 24 public examples.

```bash
python benchmarks/pilot.py --live --variant 9B --models models --baseline local/llama70 \
  --tickets "$private/tickets.jsonl" --min-accuracy 95 --p95-ms 35 --gpu 0 \
  --out local/assessment-01
```

The reference process copies the same 130-token instruction prefix on each ticket. KUDA restores a saved state and replays a fixed bucket for suffixes of up to 32 tokens. Both paths return one of three labels. The two-process-per-engine order is llama.cpp, KUDA, KUDA, llama.cpp. Each process uses one warm-up and three timed passes through the tickets. Measurements cover resident inference and the host decision. They exclude tokenization, model load, queueing and networking. The prefilled sequence is limited to 512 tokens. Each run starts at 62 °C or below and stops on a reported thermal slowdown, 85 °C, a missing sensor or a timeout.

Only the invoking user should have access to the inputs and working environment. The live command uses a private temporary directory in `/dev/shm`. Temporary files contain reconstructible token IDs and individual predictions. Normal completion removes them. A crash or system dump may leave copies. The two output files contain aggregate counts and latencies, versions, hardware and public model and executable checksums. They exclude customer text, token sequences, per-ticket labels, ticket hashes and filesystem paths. Review even the aggregate data before sharing. Nothing sends a report automatically.

### Inspect mixed lengths

The [longer 9B examples](../benchmarks/QWEN35.md#what-happens-when-tickets-get-longer) have both a standard and a tiled replay. With Python 3.10 or newer and no CUDA dependencies, compare both policies for 18 development cases and 36 additional cases.

```bash
python benchmarks/pilot.py --recorded --example mixed --variant 9B --min-accuracy 95 --p95-ms 35 --out local/mixed-standard
python benchmarks/pilot.py --recorded --example mixed --tiled --variant 9B --min-accuracy 95 --p95-ms 35 --out local/mixed-tiled
python benchmarks/pilot.py --recorded --example challenge --tiled --variant 9B --min-accuracy 95 --p95-ms 35 --out local/challenge-tiled
```

For a fresh 9B run, add `--tiled` to the live pilot. Both engines reuse an exact 133-token prefix including a three-token user header. KUDA captures 32, 48 and 64 token suffix graphs and keeps additional Q4_K weight copies. The 9B trials used about 1.7 GiB more live PyTorch memory than the standard 32-token graph. Longer suffixes automatically fall back to cached inference. The standard configuration remains the default. For each engine the report also shows pooled P95 by suffix length for groups of four or more distinct examples.

Use `--example mixed` or `--example challenge` with public data, or `--tickets` with local data. These options are mutually exclusive. The optional tiled route is also available in the local command and read-only container.

```bash
q=models/Qwen3.5-9B-GGUF
printf '%s\n' 'The desktop client will not open.' | \
  python -m kuda.qwen35 "$q/Qwen3.5-9B-Q4_K_M.gguf" --tokenizer "$q/tokenizer.json" --router --tiled
printf '%s\n' 'The desktop client will not open.' | \
  python deploy/container.py route --runtime "$private/runtime" --models models --gpus 0 --variant 9B --tiled
```

### Read the recommendation

A path qualifies when the selection for every unique ticket is stable across all measured passes, accuracy reaches the requested percentage, and each fresh process meets the specified P95 limit. P95 uses inclusive interpolation. Timing observations describe repeated work on this sample. They do not increase the number of distinct tickets.

1. `retain_baseline` means llama.cpp already passes. Keep it unless there is a separate measurable reason to migrate.
2. `shadow_kuda` means only the KUDA path meets the stated targets. Compare against independent examples without acting on the decisions. Keep the previous path available for rollback.
3. `manual_review` means neither path meets the thresholds. Inspect error cases and retest on new data before automating decisions.

The pilot addresses three-way support routing only. A different task, longer context, concurrent serving or a new GPU needs its own measurements.

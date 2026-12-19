# A supervised GPU qualification job

This is a local job recipe. The project does not register a GitHub runner, install a service, accept a webhook or schedule background jobs. Run a reviewed commit on one trusted workstation at a time. Read [GitHub's self-hosted runner guidance](https://docs.github.com/en/actions/reference/security/secure-use) before designing any hosted pipeline. Repository read access alone can have security implications on an attached runner.

## Separate public review from hardware testing

| Location | Inputs | Allowed work | Outputs to review |
| --- | --- | --- | --- |
| Public repository | Untrusted changes | Review source, run standard-library checks on a clean disposable host | Public checks, no home network access |
| Private qualification host | A full commit ID reviewed by its owner | Local build and CUDA tests with a trusted daemon | Per-device pass, failure and skip counts |
| Single idle GPU | Same reviewed commit, fixed models and baseline | Serialized numerical replay or benchmark | Timing samples, peak temperature, version and digest summary |

If using a GitHub Actions self-hosted runner later, use a separate private controller repository with tightly restricted write access and runner group access. Keep the host separate from development machines, home shares, registries and credentials. Use a fresh, disposable machine for each job. Review the entire checkout, including test scripts and build inputs. A pinned SHA establishes identity, and human review establishes trust. A public pull request, a mutable branch, an untrusted workflow artifact or a runner label alone is insufficient. Restrict token permissions to read-only source access. Keep the Docker socket outside every test container. Access to the host daemon can confer host-level privileges.

## Local job contract

Use an inspected checkout in an isolated environment and a dedicated staging directory. Do not paste arguments from issue titles or incoming pull requests. The operator provides a reviewed, full commit ID, local runtime directory and explicit device indices. Use the [staging instructions](README.md#run-the-local-docker-check) on each physical host. Do not copy a runtime from another computer.

```bash
set -euo pipefail
test -n "$REVIEWED_SHA"
test "$(git rev-parse HEAD)" = "$REVIEWED_SHA"
test -z "$(git status --porcelain --untracked-files=normal)"
python -I -c 'import sys; assert sys.version_info >= (3, 10)'
python benchmarks/verify_hybrid.py
python -m kuda.probe
python -m kuda.doctor --full
python -m pytest -q tests
python deploy/container.py build
python deploy/container.py tests --runtime "$PRIVATE_RUNTIME" --gpus "$LOCAL_INDICES" --parallel
python deploy/container.py smoke --runtime "$PRIVATE_RUNTIME" --gpus "$LOCAL_INDICES" \
    --variant 9B --models "$LOCAL_MODELS"
```

Use the parallel flag only when board power and cooling permit. The smoke test and performance measurements stay serial. Performance changes warrant a repeat in reverse order with the same build and input identities. A failure should leave the current working deployment in place.

## Coverage and stop conditions

* Use the numerical job for the supported NVIDIA targets on Linux x86-64. CPU-only runners can verify public traces, independent of a CUDA installation. A CPU replay does not validate the current physical card.
* The current Qwen3.5 records cover TITAN V, GeForce RTX 2080 and GeForce RTX 4090 with specific configurations. Each GPU has its own host, driver, toolkit, PyTorch and device-code dependencies. A missing device or a skip gets recorded as unverified. A 4090 cannot certify a Volta device.
* A Jetson board needs host-specific validation. Keep AMD separate from this CUDA template. The RX 7600 XT has separate [standalone](../docs/rocm.md) and [vLLM and BF16](../docs/rocm-serving.md) qualification commands. A passing result covers only the workloads and board exercised.
* If a device is busy, telemetry is unavailable, temperatures rise beyond the approved test envelope or a host has storage or driver errors, stop that hardware run and preserve the latest complete checkpoint.
* Inspect results before deliberately releasing any data. Keep private assessments, individual ticket outcomes, dumps, device identifiers, weights, Python runtimes and access tokens off the public repository.

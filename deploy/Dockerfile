# The build context is assembled by container.py. No registry publishing,
# toolkit downloads, model files, compiler caches or home directories.
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    PYTHONHOME=/runtime \
    PYTHONPATH=/app:/runtime/site \
    LD_LIBRARY_PATH=/runtime/deps:/runtime/site/torch/lib:/usr/local/nvidia/lib64:/usr/lib/wsl/lib \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false KUDA_CACHE=/runtime/kernels \
    HOME=/tmp XDG_CACHE_HOME=/tmp/cache CUDA_CACHE_PATH=/tmp/cuda
WORKDIR /app
COPY app/ /app/
USER 65532:65532
ENTRYPOINT ["/runtime/bin/python3.12","-B","-s","/app/entry.py"]

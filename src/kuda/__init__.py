"""Offline inference kernels for NVIDIA Volta and Turing."""
__version__ = "0.2.0"

# Loading the offline build tool should work without torch.
def __getattr__(name):
    from importlib import import_module
    groups = {"attention":["flash_attention","decode_attention"],
              "quant":["quantize","pack_codes","PackedWeight","linear"],
              "_driver":["preload"]}
    for module,names in groups.items():
        if name in names:
            obj = getattr(import_module(f".{module}",__name__),name)
            globals()[name]=obj
            return obj
    raise AttributeError(name)


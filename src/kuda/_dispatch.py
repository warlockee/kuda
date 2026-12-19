"""Only operators with an experimental HIP port go through this import."""

import torch

if torch.version.hip:
    from ._hip import launch, preload
else:
    from ._driver import launch, preload

__all__ = ["launch", "preload", "supports_device"]


def supports_device(device):
    """Identify a supported device without mapping GFX numbers to SM versions."""
    if torch.version.hip:
        from ._hip import ARCH

        props = torch.cuda.get_device_properties(device)
        return getattr(props, "gcnArchName", "").split(":")[0] == ARCH and props.warp_size == 32
    from ._arch import CAPABILITIES

    return torch.cuda.get_device_capability(device) in CAPABILITIES

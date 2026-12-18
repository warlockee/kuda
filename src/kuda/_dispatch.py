"""Only operators with an experimental HIP port go through this import."""

import torch

if torch.version.hip:
    from ._hip import launch, preload
else:
    from ._driver import launch, preload

__all__ = ["launch", "preload"]

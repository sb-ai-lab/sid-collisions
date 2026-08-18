"""Custom OmegaConf resolvers used in Hydra YAML configs.

Call :func:`register_resolvers` once at module top of every ``runs/*.py``
script before any config interpolation is resolved.
"""

import math

from omegaconf import OmegaConf


def register_resolvers() -> None:
    """Register all custom resolvers used in YAML configs (idempotent)."""

    OmegaConf.register_new_resolver("prod", math.prod, replace=True)
    OmegaConf.register_new_resolver("add", lambda x, y: x + y, replace=True)
    OmegaConf.register_new_resolver("sub", lambda x, y: x - y, replace=True)
    # Derive ``quantizer.num_codebooks`` from the model-side ``num_codebooks`` and the
    # collision solver. Standard solvers append a collision token (model sees one extra
    # column), so the quantizer needs N-1 levels. ZCR overwrites the last code without
    # appending, so it needs N levels from the quantizer.
    OmegaConf.register_new_resolver(
        "quantizer_num_codebooks",
        lambda n, solver: int(n) if str(solver) == "zcr" else int(n) - 1,
        replace=True,
    )

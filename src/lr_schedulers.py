"""Callable scheduler factories for use with SeqRecBase.configure_optimizers.

Each class is instantiated from a Hydra config and called as
``factory(optimizer, total_steps)`` inside ``configure_optimizers``.
``total_steps`` is computed via ``trainer.estimated_stepping_batches``.
"""

import math

from torch.optim.lr_scheduler import LambdaLR


class CosineWithWarmup:
    """Linear warmup followed by cosine annealing decay."""

    def __init__(self, warmup_steps: int, min_lr_ratio: float = 0.0):

        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio

    def __call__(self, optimizer, total_steps: int):

        def lr_lambda(current_step: int) -> float:
            if current_step < self.warmup_steps:
                return float(current_step) / max(1, self.warmup_steps)
            progress = float(current_step - self.warmup_steps) / max(1, total_steps - self.warmup_steps)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

        return LambdaLR(optimizer, lr_lambda)

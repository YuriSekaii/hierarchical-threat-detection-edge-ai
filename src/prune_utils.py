"""
src/prune_utils.py

Picklable C3k2 wrapper for asymmetrically pruned C3k2 modules (where cv1_a and cv1_b
may have different channel counts after DepGraph pruning).
"""

import torch
import torch.nn as nn
from ultralytics.nn.modules.block import C3k2


class C3k2Pruned(C3k2):
    """Drop-in C3k2 supporting unequal cv1 split sizes [c_a, c_b] after channel pruning."""

    def __init__(self, orig: C3k2, c_a: int, c_b: int):
        nn.Module.__init__(self)
        self.cv1 = orig.cv1
        self.cv2 = orig.cv2
        self.m = orig.m
        self.c = c_b
        self.split_sizes = (int(c_a), int(c_b))
        for attr in ("f", "i", "type", "np"):
            if hasattr(orig, attr):
                setattr(self, attr, getattr(orig, attr))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(torch.split(self.cv1(x), self.split_sizes, dim=1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

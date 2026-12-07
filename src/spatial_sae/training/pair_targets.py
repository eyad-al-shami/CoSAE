"""Patch-pair targets shared by spatial supervision sources."""

from typing import NamedTuple
from torch import Tensor


class PairMasks(NamedTuple):
    """Boolean masks identifying positive and negative ordered patch pairs."""

    positive: Tensor
    negative: Tensor

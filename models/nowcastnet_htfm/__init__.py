"""NowcastNet + NWP-HTFM Perturbation baseline adapter.

Replaces the original Gaussian Noise_Projector of NowcastNet with
NWPHTFMPerturbationProjector (heavy-tailed random-clock perturbation +
dual-lead spatial zero-mean NWP physical forcing).
"""
from __future__ import annotations

from .model import (
    DualLeadNWPPerturbationEncoder,
    NWPHTFMPerturbationProjector,
    NowcastNetHTFMModel,
    PerturbationOutput,
    RandomClockSampler,
    TruncatedLogSignature2D,
)

__all__ = [
    "NowcastNetHTFMModel",
    "NWPHTFMPerturbationProjector",
    "DualLeadNWPPerturbationEncoder",
    "RandomClockSampler",
    "TruncatedLogSignature2D",
    "PerturbationOutput",
]

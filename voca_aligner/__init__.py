"""
VocaAligner: Forced Alignment Subsystem for VocaAI
===================================================
Provides modular access to:
  1. SOFA (Singing-Oriented Forced Aligner): high-precision singing phoneme alignment.
  2. MMS (Meta Massively Multilingual Speech Forced Aligner): universal multilingual speech CTC aligner.
"""

from .sofa_aligner import SOFAAligner
from .mms_aligner import MMSAligner


def get_aligner(aligner_type="sofa", device="cpu", sofa_ckpt=None):
    """
    Factory function returning an aligner instance.
    """
    name = (aligner_type or "sofa").strip().lower()
    if name == "sofa":
        return SOFAAligner(default_ckpt=sofa_ckpt)
    elif name in ("mms", "mms_fa"):
        return MMSAligner(device=device)
    else:
        raise ValueError(f"Unknown aligner: {aligner_type}. Choose 'sofa' or 'mms'.")


__all__ = ["SOFAAligner", "MMSAligner", "get_aligner"]

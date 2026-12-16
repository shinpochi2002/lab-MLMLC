"""Explicit threshold for legacy hierarchy and final API predictions."""
import os


def inference_threshold() -> float:
    value = float(os.environ.get("INFERENCE_THRESHOLD", "0.5"))
    if not 0.0 <= value <= 1.0:
        raise ValueError("INFERENCE_THRESHOLD must be finite and between 0 and 1")
    return value

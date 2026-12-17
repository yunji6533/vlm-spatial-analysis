"""Row-major runs alternating between background and foreground."""
import numpy as np


def encode_rle(mask):
    data = np.asarray(mask, dtype=bool)
    if data.ndim != 2 or data.size == 0:
        raise ValueError("Expected a nonempty 2-D mask")
    flat = data.ravel()
    cuts = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.r_[0, cuts, flat.size]).tolist()
    return [0, *counts] if flat[0] else counts


def decode_rle(counts, height, width):
    if min(height, width) <= 0 or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Invalid mask dimensions or counts")
    if sum(counts) != height * width:
        raise ValueError("Mask size does not match the frame")
    values = np.arange(len(counts)) % 2 == 1
    return np.repeat(values, counts).reshape(height, width)

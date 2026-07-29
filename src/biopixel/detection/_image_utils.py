"""Shared image utility functions for all segmentation classes.

Eliminates 4× duplication of identical _get_tensor / _find_max_intensity_slice
private methods that previously existed in CellPoseDetector, MacrophageDetector2,
PodosomeDetector, and SignalDetector.
"""

from __future__ import annotations

import numpy as np


def _extract_channel(array: np.ndarray, channel: int) -> np.ndarray:
    """Extract a single-channel 3D tensor from a 5D or 4D microscopy array.

    Interprets arrays in TZCYX (5D) or ZCYX (4D) dimension order, matching the
    standard output of imagetensors.ImageReader.

    Args:
        array: Input image array of shape (T, Z, C, Y, X) or (Z, C, Y, X).
               Arrays with fewer dimensions are returned unchanged.
        channel: Zero-based channel index to extract.

    Returns:
        3D array (Z, Y, X) for the requested channel.
    """
    if array.ndim == 5:
        # TZCYX: take the first time point, then index by channel
        return array[0, :, channel, :, :]
    if array.ndim == 4:
        # ZCYX: index by channel directly
        return array[:, channel, :, :]
    return array


def _find_max_intensity_slice(z_stack: np.ndarray) -> np.ndarray:
    """Return the 2D z-slice with the highest summed pixel intensity.

    Used to locate the focal plane with the most signal, typically for
    running 2D Cellpose detection on the most representative plane of a
    confocal z-stack.

    Args:
        z_stack: 3D array (Z, Y, X).

    Returns:
        2D array (Y, X) — the slice with the largest sum of pixel values.
    """
    intensity_sums = np.sum(z_stack, axis=(1, 2))
    best_z = int(np.argmax(intensity_sums))
    return z_stack[best_z]

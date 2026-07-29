"""Private image utility functions — not part of the public API."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import tifffile
from PIL import Image


def save_tif(
    image: np.ndarray,
    path: str | Path,
    metadata: dict,
    photometric: str = 'minisblack',
    imagej: bool = True,
) -> None:
    """Save a 5D TIFF array with ImageJ-compatible metadata.

    Args:
        image: 5D array (T, Z, C, Y, X).
        path: Destination file path; parent directories are created if absent.
        metadata: ImageJ-compatible metadata dict (keys: x_resolution, y_resolution, etc.).
        photometric: TIFF photometric interpretation. Defaults to 'minisblack'.
        imagej: Embed ImageJ metadata when True. Defaults to True.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        str(dest),
        image,
        photometric=photometric,
        imagej=imagej,
        resolution=(metadata['x_resolution'], metadata['y_resolution']),
        metadata=metadata,
    )


def normalize_to_uint8(image_array: np.ndarray) -> np.ndarray:
    """Normalize an image array to [0, 255] and return as uint8.

    Args:
        image_array: Input array of dtype uint8, uint16, or float64.

    Returns:
        Normalized uint8 array of the same shape.

    Raises:
        ValueError: If the dtype is not one of uint8, uint16, float64.
    """
    supported = {np.dtype('uint8'), np.dtype('uint16'), np.dtype('float64')}
    if image_array.dtype not in supported:
        raise ValueError(f'Unsupported dtype {image_array.dtype!r}. Supported: uint8, uint16, float64')

    lo, hi = float(image_array.min()), float(image_array.max())
    if hi == lo:
        return np.zeros_like(image_array, dtype=np.uint8)
    normalized = (image_array.astype(np.float64) - lo) * (255.0 / (hi - lo))
    return normalized.astype(np.uint8)


def save_as_png(image_array: np.ndarray, path: str | Path) -> None:
    """Save a 2D array as a PNG file, normalizing to 8-bit if required.

    Args:
        image_array: 2D NumPy array; non-2D arrays are squeezed first.
        path: Destination file path.

    Raises:
        ValueError: If the squeezed array is not 2D.
    """
    arr = np.squeeze(image_array)
    if arr.ndim != 2:
        raise ValueError(f'Expected a 2D image after squeezing; got shape {arr.shape}')
    if arr.dtype != np.uint8:
        arr = normalize_to_uint8(arr)
    Image.fromarray(arr).save(str(path))


def load_5d_tif(tiff_path: str | Path) -> tuple[np.ndarray, dict, tuple[float, float], tuple]:
    """Load a multi-dimensional TIFF into a 5D (TZCYX) NumPy array.

    Args:
        tiff_path: Path to the TIFF file.

    Returns:
        Tuple of (array_5d, imagej_metadata, (x_res, y_res), (spacing, channels, frames, slices)).
    """
    all_axes = 'TZCYX'
    path = str(tiff_path)
    with tifffile.TiffFile(path) as tif:
        data = tifffile.imread(path)
        axes = tif.series[0].axes
        metadata = tif.imagej_metadata or {}

        x_tag = tif.pages[0].tags['XResolution'].value
        y_tag = tif.pages[0].tags['YResolution'].value
        x_resolution = float(x_tag[0]) / float(x_tag[1])
        y_resolution = float(y_tag[0]) / float(y_tag[1])

        for idx, dim in enumerate(all_axes):
            if dim not in axes:
                data = np.expand_dims(data, axis=idx)

        config = (
            metadata.get('spacing', 0.0),
            data.shape[2],   # channels
            data.shape[0],   # frames
            data.shape[1],   # slices
        )
        return data, metadata, (x_resolution, y_resolution), config


def get_ranges(image_array: np.ndarray) -> dict[str, tuple | int]:
    """Compute per-channel display ranges for a 5D TZCYX image array.

    Args:
        image_array: 5D array of shape (T, Z, C, Y, X).

    Returns:
        Dict with keys:
        - 'Ranges': flat tuple of alternating (min, max) per channel.
        - 'min': global minimum across all channels.
        - 'max': global maximum across all channels.

    Raises:
        ValueError: If the input array is not 5D.
    """
    if image_array.ndim != 5:
        raise ValueError(f'Expected a 5D array (T, Z, C, Y, X); got shape {image_array.shape}')

    channel_mins: list[float] = []
    channel_maxes: list[float] = []
    flat_ranges: list[float] = []

    for c in range(image_array.shape[2]):
        channel = image_array[:, :, c, :, :]
        lo = float(np.min(channel))
        hi = float(np.max(channel))
        channel_mins.append(lo)
        channel_maxes.append(hi)
        flat_ranges.extend([lo, hi])

    return {
        'Ranges': tuple(round(v, 1) for v in flat_ranges),
        'min': int(np.min(channel_mins)),
        'max': int(np.max(channel_maxes)),
    }


def channel_range_stats(image_array: np.ndarray, channel: int) -> Optional[tuple[float, float]]:
    """Return (min, max) for a single channel of a 5D array, or None if channel is invalid.

    Args:
        image_array: 5D array (T, Z, C, Y, X).
        channel: Channel index to inspect.

    Returns:
        (min, max) tuple or None if the channel index is out of bounds.
    """
    if channel < 0 or channel >= image_array.shape[2]:
        return None
    data = image_array[:, :, channel, :, :]
    return float(np.min(data)), float(np.max(data))

"""PodosomeOverlayRenderer — per-cell diagnostic overlays for profiling pipeline QC."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from biopixel._internal.image_tools import normalize_to_uint8, save_tif
from biopixel.models.podosome import Podosome, PodosomeCellResult

_FILL_ALPHA: float = 0.4
_CONTOUR_ALPHA: float = 0.9
_CONTOUR_WIDTH: float = 1.2
_FIGURE_DPI: int = 150
_FIGURE_SIZE: tuple[float, float] = (8.0, 8.0)

_TIF_METADATA: dict = {
    'x_resolution': 1.0,
    'y_resolution': 1.0,
    'axes': 'TZCYX',
    'ImageDescription': (
        'BioPixel podosome profiling diagnostic overlay. '
        'Ch1=Structure channel (normalised uint16). '
        'Ch2=Podosome labels, apply Glasbey LUT in FIJI (uint16, value=podosome ID).'
    ),
}


class PodosomeOverlayRenderer:
    """Render per-cell podosome diagnostic overlays for profiling pipeline quality control.

    This renderer operates statelessly — the profiling pipeline's aggregated result
    model does not retain per-cell geometry, so overlays must be written inline
    during processing. Use the render_cell static method from within the pipeline
    loop, while the cell image and podosome geometry are still in memory.

    Each call writes two files sharing the same stem:
    - {stem}.png: 2D grayscale max-projection with coloured podosome fills and
      contour outlines.
    - {stem}.tif: 2-channel 3D TIFF (structure + podosome label map) for FIJI.

    Example:
        >>> import numpy as np
        >>> from pathlib import Path
        >>> from biopixel.models.podosome import PodosomeCellResult
        >>> from biopixel.visualization.podosome_overlay import PodosomeOverlayRenderer
        >>> cell = np.zeros((1, 5, 2, 64, 64), dtype=np.uint16)
        >>> result = PodosomeCellResult(cell_id=1)
        >>> PodosomeOverlayRenderer.render_cell(cell, result, Path('/tmp/podosome_f01_s01_c01'))
    """

    @staticmethod
    def render_cell(
        cell_image: np.ndarray,
        podosome_result: PodosomeCellResult,
        output_stem: Path,
        dpi: int = _FIGURE_DPI,
    ) -> None:
        """Render and save PNG and 3D TIF overlays for one profiling cell.

        Writes {output_stem}.png and {output_stem}.tif. Parent directories are
        created automatically.

        Args:
            cell_image: Full cell image tensor (T, Z, C, Y, X) or (Z, C, Y, X);
                        structure channel is index 0.
            podosome_result: Assembled podosome geometry for this cell.
            output_stem: File path without extension; both outputs share this stem.
            dpi: PNG output resolution in dots per inch.

        Example:
            >>> import numpy as np
            >>> from pathlib import Path
            >>> from biopixel.models.podosome import PodosomeCellResult
            >>> from biopixel.visualization.podosome_overlay import PodosomeOverlayRenderer
            >>> cell = np.zeros((1, 5, 2, 64, 64), dtype=np.uint16)
            >>> result = PodosomeCellResult(cell_id=1)
            >>> PodosomeOverlayRenderer.render_cell(cell, result, Path('/tmp/cell_01'))
        """
        output_stem.parent.mkdir(parents=True, exist_ok=True)
        structure_3d = _extract_structure_channel(cell_image, channel=0)
        background = normalize_to_uint8(structure_3d.max(axis=0).astype(np.float64))

        _write_png(background, podosome_result.podosomes, output_stem.with_suffix('.png'), dpi)
        _write_tif(structure_3d, podosome_result.podosomes, output_stem.with_suffix('.tif'))


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _extract_structure_channel(cell_image: np.ndarray, channel: int) -> np.ndarray:
    """Extract one channel from a (T, Z, C, Y, X) or (Z, C, Y, X) array → (Z, H, W)."""
    ndim = cell_image.ndim
    if ndim == 5:
        return cell_image[:, :, channel, :, :].max(axis=0)
    if ndim == 4:
        return cell_image[:, channel, :, :]
    raise ValueError(f'Expected 4D or 5D cell image; got {ndim}D (shape {cell_image.shape}).')


def _write_png(
    background: np.ndarray,
    podosomes: dict[int, Podosome],
    path: Path,
    dpi: int,
) -> None:
    """Render and save the 2D PNG overlay."""
    sns.set_theme(style='white')
    fig, ax = plt.subplots(figsize=_FIGURE_SIZE)
    ax.imshow(background, cmap='gray', origin='upper', zorder=0)

    h, w = background.shape
    color_layer = np.zeros((h, w, 4), dtype=np.float32)

    for podosome in podosomes.values():
        rgb = (podosome.color[0] / 255.0, podosome.color[1] / 255.0, podosome.color[2] / 255.0)
        for slice_data in podosome.dilated_slices.values():
            for y, x in slice_data.pixels:
                if 0 <= y < h and 0 <= x < w:
                    color_layer[y, x, 0] = rgb[0]
                    color_layer[y, x, 1] = rgb[1]
                    color_layer[y, x, 2] = rgb[2]
                    color_layer[y, x, 3] = _FILL_ALPHA

    if color_layer[:, :, 3].any():
        ax.imshow(color_layer, origin='upper', zorder=1)

    for podosome in podosomes.values():
        if not podosome.dilated_slices:
            continue
        best = max(podosome.dilated_slices.values(), key=lambda s: s.area)
        if best.contour is None:
            continue
        pts = best.contour.reshape(-1, 2)
        rgb = (podosome.color[0] / 255.0, podosome.color[1] / 255.0, podosome.color[2] / 255.0)
        ax.plot(
            np.append(pts[:, 0], pts[0, 0]),
            np.append(pts[:, 1], pts[0, 1]),
            color=rgb,
            linewidth=_CONTOUR_WIDTH,
            alpha=_CONTOUR_ALPHA,
            zorder=2,
        )

    ax.set_title(f'Podosomes Detected: {len(podosomes)}', fontsize=11, pad=6)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(str(path), dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def _write_tif(
    structure_3d: np.ndarray,
    podosomes: dict[int, Podosome],
    path: Path,
) -> None:
    """Write the 2-channel 3D TIFF (structure + podosome label map)."""
    z, h, w = structure_3d.shape
    label_map = _build_label_map(podosomes, (z, h, w))

    lo, hi = float(structure_3d.min()), float(structure_3d.max())
    structure_u16 = (
        ((structure_3d.astype(np.float64) - lo) / max(hi - lo, 1.0)) * 65535
    ).astype(np.uint16)

    stack = np.stack([structure_u16, label_map], axis=1)  # (Z, 2, H, W)
    tif_array = stack[np.newaxis, ...]  # (1, Z, 2, H, W) = TZCYX
    save_tif(tif_array, path, metadata=_TIF_METADATA)


def _build_label_map(
    podosomes: dict[int, Podosome],
    shape: tuple[int, int, int],
) -> np.ndarray:
    """Build a (Z, H, W) uint16 podosome label map from raw-slice pixel data."""
    label_map = np.zeros(shape, dtype=np.uint16)
    z_max, h_max, w_max = shape
    for podo_id, podosome in podosomes.items():
        for z_idx, slice_data in podosome.slices.items():
            if z_idx >= z_max:
                continue
            for y, x in slice_data.pixels:
                if 0 <= y < h_max and 0 <= x < w_max:
                    label_map[z_idx, y, x] = podo_id
    return label_map

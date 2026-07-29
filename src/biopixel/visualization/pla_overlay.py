"""PlaOverlayRenderer — per-cell diagnostic overlays for PLA experiment quality control."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import lutopia as lt
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Circle, Patch

from biopixel._internal.image_tools import normalize_to_uint8, save_tif
from biopixel.models.podosome import Podosome
from biopixel.models.results import CellSnapshot, PLACellResult, PLAExperimentResult
from biopixel.models.signal import Signal

_log = logging.getLogger(__name__)

# Signal classification colours drawn from the glasbey_category10 categorical
# palette. NOTE: lutopia's own `tab10` palette data collapses all 10 anchors to
# a single colour (upstream bug) — glasbey_category10 carries the correct,
# distinct tab10-equivalent sequence instead. Indexed via `.colors` directly
# rather than `.sample()`, since its domain spans 256 anchors on 0..1 and
# `.sample(n)` would evenly sample the whole palette rather than the first n
# category colours.
_GLASBEY10 = lt.glasbey_category10.colors
_ASSOC_COLOR: tuple[float, float, float] = (
    float(_GLASBEY10[2, 0]), float(_GLASBEY10[2, 1]), float(_GLASBEY10[2, 2]),
)
_NOASSOC_COLOR: tuple[float, float, float] = (
    float(_GLASBEY10[3, 0]), float(_GLASBEY10[3, 1]), float(_GLASBEY10[3, 2]),
)

_PODO_FILL_ALPHA: float = 0.35
_PODO_CONTOUR_ALPHA: float = 0.9
_PODO_CONTOUR_WIDTH: float = 1.2
_SIGNAL_ALPHA: float = 0.85
_SIGNAL_DISPLAY_RADIUS: int = 3
"""Fixed display radius (pixels) for PLA signal markers. Detected `signal.radius`
values are segmentation artifacts, not real geometry — puncta are point sources
and are drawn at a uniform size regardless of detected blob size."""
_FIGURE_DPI: int = 150
_FIGURE_SIZE: tuple[float, float] = (8.0, 8.0)

_TIF_METADATA: dict = {
    'x_resolution': 1.0,
    'y_resolution': 1.0,
    'axes': 'TZCYX',
    'ImageDescription': (
        'BioPixel PLA diagnostic overlay. '
        'Ch1=Structure (normalised uint16). '
        'Ch2=Podosome labels, apply Glasbey LUT in FIJI (uint16, value=podosome ID). '
        'Ch3=PLA signal overlay (uint16: 1=podosome-associated, 2=non-podosome).'
    ),
}


class PlaOverlayRenderer:
    """Render per-cell diagnostic PNG overlays from a cached PLA experiment result.

    Consumes the CellSnapshot stored in each PLACellResult to produce 2D PNG
    overlays: a grayscale max-projection background with per-podosome coloured
    fills and colour-coded PLA signal dots.

    3D TIF overlays are produced separately by write_cell_overlay_tif, called
    inline during pipeline processing while the full image stack is in memory.
    Re-rendering TIFs from cache is not supported; re-run the pipeline.

    Cells without a snapshot (loaded from an old .bpx cache) are skipped with a
    log notice. Populate snapshots by re-running with force_recompute=True on
    PlaPipeline.run().

    Attributes:
        result: Experiment result to render.
        output_dir: Root directory for overlay output; treatment/ and control/
                    subdirectories are created automatically.

    Example:
        >>> from pathlib import Path
        >>> from biopixel.visualization.pla_overlay import PlaOverlayRenderer
        >>> from biopixel.models.results import PLAExperimentResult
        >>> result = PLAExperimentResult()
        >>> renderer = PlaOverlayRenderer(result, Path('/tmp/overlays'))
        >>> renderer.render_all()
    """

    def __init__(self, result: PLAExperimentResult, output_dir: Path | str) -> None:
        """Initialise the renderer.

        Args:
            result: Experiment result containing per-cell snapshots.
            output_dir: Root output directory; subdirs are created as needed.
        """
        self._result = result
        self._output_dir = Path(output_dir)

    def render_all(self, dpi: int = _FIGURE_DPI) -> None:
        """Render PNG overlays for every cell that carries a snapshot.

        Outputs are written to {output_dir}/treatment/ or {output_dir}/control/
        with filenames of the form cell_fXX_sXX_cXX.png.

        Args:
            dpi: Output image resolution in dots per inch. Defaults to 150.
        """
        for cell_result in self._result.cells:
            snapshot: Optional[CellSnapshot] = getattr(cell_result, 'snapshot', None)
            if snapshot is None:
                _log.info(
                    'Skipping cell f%02d_s%02d_c%02d — no snapshot. '
                    'Re-run pipeline with force_recompute=True to generate overlays.',
                    cell_result.file_idx,
                    cell_result.scene_idx,
                    cell_result.cell_idx,
                )
                continue

            subdir = self._output_dir / ('control' if cell_result.is_control else 'treatment')
            subdir.mkdir(parents=True, exist_ok=True)
            stem = _cell_stem(cell_result.file_idx, cell_result.scene_idx, cell_result.cell_idx)
            png_path = subdir / f'{stem}.png'

            fig = self.render_cell(cell_result, save_path=png_path, dpi=dpi)
            plt.close(fig)

    def render_cell(
        self,
        cell_result: PLACellResult,
        save_path: Optional[Path] = None,
        dpi: int = _FIGURE_DPI,
        show: bool = False,
    ) -> plt.Figure:
        """Render the diagnostic PNG overlay for a single cell.

        Composes three layers: grayscale background from the structure channel
        max-projection, per-podosome coloured fills with contour outlines, and
        PLA signal dots colour-coded by podosome association status.

        Args:
            cell_result: Cell result carrying a populated CellSnapshot.
            save_path: If provided, save the figure at this path.
            dpi: Figure output resolution.
            show: If True, display the figure interactively.

        Returns:
            The rendered matplotlib Figure (caller is responsible for closing it).

        Raises:
            ValueError: If cell_result carries no snapshot data.

        Example:
            >>> from biopixel.models.results import PLACellResult, PLAExperimentResult
            >>> from biopixel.visualization.pla_overlay import PlaOverlayRenderer
            >>> result = PLAExperimentResult()
            >>> renderer = PlaOverlayRenderer(result, '/tmp/overlays')
            >>> import matplotlib.pyplot as plt
            >>> fig = renderer.render_cell(PLACellResult())  # doctest: +SKIP
        """
        snapshot: Optional[CellSnapshot] = getattr(cell_result, 'snapshot', None)
        if snapshot is None:
            raise ValueError(
                f'PLACellResult f{cell_result.file_idx}_s{cell_result.scene_idx}'
                f'_c{cell_result.cell_idx} carries no snapshot data.'
            )

        sns.set_theme(style='white')
        fig, ax = plt.subplots(figsize=_FIGURE_SIZE)

        ax.imshow(snapshot.background_image, cmap='gray', origin='upper', zorder=0)
        _render_podosome_layer(ax, snapshot)
        _render_signal_layer(ax, cell_result.signals)
        _render_legend(ax)

        condition = 'Control' if cell_result.is_control else 'Treatment'
        ax.set_title(
            f'Cell {cell_result.cell_idx} · File {cell_result.file_idx} '
            f'· Scene {cell_result.scene_idx} · {condition}',
            fontsize=11,
            pad=6,
        )
        ax.axis('off')
        fig.tight_layout()

        if save_path is not None:
            fig.savefig(str(save_path), dpi=dpi, bbox_inches='tight')

        if show:
            plt.show()

        return fig


def write_cell_overlay_tif(
    cell_image: np.ndarray,
    signals: list[Signal],
    podosomes: dict[int, Podosome],
    output_path: Path,
) -> None:
    """Write a three-channel 3D TIFF overlay for one PLA cell.

    Produces a FIJI/ImageJ-compatible TIFF (T=1, Z, C=3, Y, X) containing:
    - Channel 1: structure channel, normalised to uint16.
    - Channel 2: podosome label map (uint16, each value = podosome ID, 0 = background).
      Apply the Glasbey LUT in FIJI to visualise individual podosomes.
    - Channel 3: PLA signal association overlay (uint16: 1 = podosome-associated,
      2 = non-podosome, 0 = no signal at that voxel).

    Args:
        cell_image: Full cell image tensor (T, Z, C, Y, X) or (Z, C, Y, X).
        signals: Detected PLA signals with podosome association status populated.
        podosomes: Per-podosome geometry keyed by podosome ID.
        output_path: Destination .tif path; parent directories are created.

    Example:
        >>> import numpy as np
        >>> from pathlib import Path
        >>> from biopixel.visualization.pla_overlay import write_cell_overlay_tif
        >>> img = np.zeros((1, 5, 2, 64, 64), dtype=np.uint16)
        >>> write_cell_overlay_tif(img, [], {}, Path('/tmp/cell_f01_s01_c01.tif'))
    """
    structure_3d = _extract_structure_channel(cell_image, channel=-1)
    z, h, w = structure_3d.shape

    podo_labels = _build_podosome_label_map(podosomes, (z, h, w))
    signal_overlay = _build_signal_overlay(signals, (z, h, w))

    lo, hi = float(structure_3d.min()), float(structure_3d.max())
    structure_u16 = (
        ((structure_3d.astype(np.float64) - lo) / max(hi - lo, 1.0)) * 65535
    ).astype(np.uint16)

    stack = np.stack(
        [structure_u16, podo_labels, signal_overlay.astype(np.uint16)],
        axis=1,
    )  # (Z, 3, H, W)
    tif_array = stack[np.newaxis, ...]  # (1, Z, 3, H, W) = TZCYX

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_tif(tif_array, output_path, metadata=_TIF_METADATA)


# ---------------------------------------------------------------------------
# Private rendering helpers
# ---------------------------------------------------------------------------


def _cell_stem(file_idx: int, scene_idx: int, cell_idx: int) -> str:
    return f'cell_f{file_idx:02d}_s{scene_idx:02d}_c{cell_idx:02d}'


def _extract_structure_channel(cell_image: np.ndarray, channel: int) -> np.ndarray:
    """Extract one channel from a (T, Z, C, Y, X) or (Z, C, Y, X) array → (Z, H, W)."""
    ndim = cell_image.ndim
    if ndim == 5:
        return cell_image[:, :, channel, :, :].max(axis=0)
    if ndim == 4:
        return cell_image[:, channel, :, :]
    raise ValueError(f'Expected 4D or 5D cell image; got {ndim}D (shape {cell_image.shape}).')


def _render_podosome_layer(ax: plt.Axes, snapshot: CellSnapshot) -> None:
    """Draw per-podosome coloured fills and contour outlines onto ax."""
    h, w = snapshot.background_image.shape
    color_layer = np.zeros((h, w, 4), dtype=np.float32)

    for podosome in snapshot.podosomes.values():
        rgb = (podosome.color[0] / 255.0, podosome.color[1] / 255.0, podosome.color[2] / 255.0)
        for slice_data in podosome.dilated_slices.values():
            for y, x in slice_data.pixels:
                if 0 <= y < h and 0 <= x < w:
                    color_layer[y, x, 0] = rgb[0]
                    color_layer[y, x, 1] = rgb[1]
                    color_layer[y, x, 2] = rgb[2]
                    color_layer[y, x, 3] = _PODO_FILL_ALPHA

    if color_layer[:, :, 3].any():
        ax.imshow(color_layer, origin='upper', zorder=1)

    for podosome in snapshot.podosomes.values():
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
            linewidth=_PODO_CONTOUR_WIDTH,
            alpha=_PODO_CONTOUR_ALPHA,
            zorder=2,
        )


def _render_signal_layer(ax: plt.Axes, signals: list[Signal]) -> None:
    """Draw colour-coded PLA signal circles onto ax."""
    for signal in signals:
        if signal.center is None or not signal.is_valid:
            continue
        x, y = signal.center
        color = _ASSOC_COLOR if signal.podosome_associated else _NOASSOC_COLOR
        ax.add_patch(
            Circle(
                (x, y),
                radius=_SIGNAL_DISPLAY_RADIUS,
                color=color,
                alpha=_SIGNAL_ALPHA,
                linewidth=0,
                zorder=3,
            )
        )


def _render_legend(ax: plt.Axes) -> None:
    """Add a two-entry association legend to ax."""
    elements = [
        Patch(facecolor=_ASSOC_COLOR, alpha=_SIGNAL_ALPHA, label='Podosome-Associated'),
        Patch(facecolor=_NOASSOC_COLOR, alpha=_SIGNAL_ALPHA, label='Non-Podosome'),
    ]
    ax.legend(handles=elements, loc='lower right', fontsize=9, framealpha=0.7, edgecolor='none')


def _build_podosome_label_map(
    podosomes: dict[int, Podosome],
    shape: tuple[int, int, int],
) -> np.ndarray:
    """Reconstruct a (Z, H, W) uint16 label map from podosome raw-slice data."""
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


def _build_signal_overlay(
    signals: list[Signal],
    shape: tuple[int, int, int],
) -> np.ndarray:
    """Build a (Z, H, W) uint8 signal classification overlay.

    Voxel values: 0 = no signal, 1 = podosome-associated, 2 = non-podosome.
    Each signal is drawn as a filled circle at its detection z-slice.
    """
    overlay = np.zeros(shape, dtype=np.uint8)
    z_max, h_max, w_max = shape
    for signal in signals:
        if signal.center is None or signal.z is None or not signal.is_valid:
            continue
        x, y, z = signal.center[0], signal.center[1], signal.z
        if not (0 <= z < z_max):
            continue
        value = 1 if signal.podosome_associated else 2
        cv2.circle(overlay[z], (x, y), _SIGNAL_DISPLAY_RADIUS, value, thickness=-1)
    return overlay

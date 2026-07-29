"""Podosome3DAssembler — builds typed 3D Podosome objects from a segmentation mask.

Replaces the god-class PodosomeManager with a single-responsibility assembler:
given a 3D binary mask from Cellpose, it produces a PodosomeCellResult containing
fully typed Podosome objects with per-slice pixel data, centroids, and volumes.

Derived properties (dilated_masks, label_map, topographic_map) are computed lazily
via cached_property so the caller can access them without re-running the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Optional

import cv2
import numpy as np

from biopixel.config import (
    PODOSOME_SIZE_UM,
    RESOLUTION_XY,
    RESOLUTION_Z,
    DetectionConfig,
)
from biopixel.models.podosome import Podosome, PodosomeCellResult, SliceData

_DILATION_MARGIN: int = 30


@dataclass
class Podosome3DAssembler:
    """Assemble a PodosomeCellResult from a 3D segmentation mask.

    Applies morphological dilation in XY and Z to each podosome mask, extracts
    per-slice contour and pixel data, computes centroids and bounding boxes, and
    normalises volumes relative to the cell's population.

    The assembled result is accessed via :meth:`assemble`. Spatial analysis properties
    (dilated_masks, label_map, topographic_map) are computed lazily after assembly.

    Attributes:
        mask_3d: 3D labelled mask (Z, Y, X) where each unique integer > 0 is one podosome.
        size_um: Physical dilation kernel size in µm. Defaults to PODOSOME_SIZE_UM.
        resolution_xy: Pixels per µm in XY. Defaults to RESOLUTION_XY.
        resolution_z: Pixels per µm in Z. Defaults to RESOLUTION_Z.
        cell_id: Optional identifier for the parent cell.
    """

    mask_3d: np.ndarray
    size_um: float = field(default=PODOSOME_SIZE_UM)
    resolution_xy: float = field(default=RESOLUTION_XY)
    resolution_z: float = field(default=RESOLUTION_Z)
    cell_id: int = field(default=0)

    def __post_init__(self) -> None:
        kernel_xy, kernel_z = _generate_kernels(self.size_um, self.resolution_xy, self.resolution_z)
        self._kernel_xy = kernel_xy
        self._kernel_z = kernel_z
        self._cell_result: Optional[PodosomeCellResult] = None

    def assemble(self) -> PodosomeCellResult:
        """Run the full assembly pipeline and return the populated result.

        Processes each unique podosome ID from mask_3d, dilates it, extracts per-slice
        data, computes geometry, and normalises volumes. The result is cached internally
        so that the spatial properties can access it.

        Returns:
            PodosomeCellResult containing all assembled Podosome objects.
        """
        podosomes: dict[int, Podosome] = {}

        for podosome_id in np.unique(self.mask_3d):
            if podosome_id == 0:
                continue

            binary_mask = (self.mask_3d == podosome_id).astype(np.uint8)
            dilated_mask = self._dilate_podosome_mask(binary_mask)
            podosomes[podosome_id] = self._build_podosome(int(podosome_id), binary_mask, dilated_mask)

        cell = PodosomeCellResult(
            cell_id=self.cell_id,
            podosomes=podosomes,
            label_map=self.mask_3d,
        )
        _normalise_relative_volumes(cell)
        self._cell_result = cell
        return cell

    @property
    def cell_result(self) -> PodosomeCellResult:
        """The assembled result; calls assemble() if not yet run."""
        if self._cell_result is None:
            self.assemble()
        return self._cell_result  # type: ignore[return-value]

    @cached_property
    def dilated_masks(self) -> np.ndarray:
        """3D binary dilation of the full labelled mask (all podosomes combined)."""
        return _dilate_mask_3d(self.mask_3d, self._kernel_xy, self._kernel_z)

    @cached_property
    def label_map(self) -> np.ndarray:
        """3D object array mapping each voxel to the set of overlapping podosome IDs.

        Dtype is object; each non-None voxel holds a tuple of integer podosome IDs.
        Used by PlaSignalMapper to assign signals to specific podosomes.
        """
        return _build_label_map(self.cell_result, self.mask_3d.shape)

    @cached_property
    def topographic_map(self) -> np.ndarray:
        """3D float32 heatmap encoding the relative z-height of each podosome voxel.

        Values within the podosome's original z-extent are in [0, 1]; voxels in the
        dilated region above/below receive extrapolated values outside this range.
        """
        return _build_topographic_map(self.mask_3d, self.cell_result)

    # ------------------------------------------------------------------
    # Private construction helpers
    # ------------------------------------------------------------------

    def _dilate_podosome_mask(self, binary_mask: np.ndarray) -> np.ndarray:
        """Dilate a single binary podosome mask, cropped for efficiency then reinserted."""
        cropped, start = _crop_with_margin(binary_mask, _DILATION_MARGIN)
        if cropped is None or start is None:
            return np.zeros_like(binary_mask)
        dilated = _dilate_mask_3d(cropped, self._kernel_xy, self._kernel_z)
        return _reinsert_mask(binary_mask.shape, dilated, start)

    def _build_podosome(
        self,
        podosome_id: int,
        binary_mask: np.ndarray,
        dilated_mask: np.ndarray,
    ) -> Podosome:
        """Construct a Podosome object from raw and dilated slice masks.

        Args:
            podosome_id: Unique integer ID for this podosome.
            binary_mask: 3D binary mask (Z, Y, X) of the raw podosome.
            dilated_mask: 3D binary mask (Z, Y, X) of the dilated podosome.

        Returns:
            Fully populated Podosome with per-slice data, centroid, and volumes.
        """
        podosome = Podosome(id=podosome_id)

        for z in range(binary_mask.shape[0]):
            podosome._add_slice_data(
                z=z,
                contour=_first_contour((binary_mask[z] * 255).astype(np.uint8)),
                pixels=_mask_pixels(binary_mask[z]),
                area=_mask_area(binary_mask[z]),
                dilated=False,
            )
            podosome._add_slice_data(
                z=z,
                contour=_first_contour((dilated_mask[z] * 255).astype(np.uint8)),
                pixels=_mask_pixels(dilated_mask[z]),
                area=_mask_area(dilated_mask[z]),
                dilated=True,
            )

        podosome.volume = float(np.sum(binary_mask > 0))

        if podosome.slices:
            podosome._calculate_centroid()
            podosome._calculate_bounding_box(dilated=False)
            podosome._calculate_bounding_box(dilated=True)

        return podosome


# ---------------------------------------------------------------------------
# Module-level helper functions (pure, no self)
# ---------------------------------------------------------------------------

def _generate_kernels(
    size_um: float,
    resolution_xy: float,
    resolution_z: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate elliptical dilation kernels from physical dimensions.

    Args:
        size_um: Desired kernel radius in µm.
        resolution_xy: Pixels per µm in XY.
        resolution_z: Pixels per µm in Z.

    Returns:
        (kernel_xy, kernel_z) — OpenCV elliptical structuring elements.
    """
    r_xy = int(round(size_um * resolution_xy))
    r_z = int(round(size_um * resolution_z))
    sz_xy = 2 * r_xy + 1
    sz_z = 2 * r_z + 1
    kernel_xy = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sz_xy, sz_xy))
    kernel_z = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sz_z, sz_z))
    return kernel_xy, kernel_z


def _dilate_mask_3d(
    segmentation_3d: np.ndarray,
    kernel_xy: np.ndarray,
    kernel_z: np.ndarray,
    iterations: int = 1,
) -> np.ndarray:
    """Apply anisotropic morphological dilation to a 3D mask in all three axes.

    Dilates in XY per slice, then in YZ per row, then in XZ per column,
    and takes the element-wise maximum of all three passes.

    Args:
        segmentation_3d: 3D array (Z, Y, X); any value > 0 is treated as foreground.
        kernel_xy: Elliptical structuring element for XY dilation.
        kernel_z: Elliptical structuring element for Z dilation.
        iterations: Number of dilation iterations.

    Returns:
        uint8 binary dilation of the same shape as the input.
    """
    binary = np.where(segmentation_3d > 0, 255, 0).astype(np.uint8)
    out_xy = np.zeros_like(binary)
    for z in range(binary.shape[0]):
        out_xy[z] = cv2.dilate(binary[z], kernel_xy, iterations=iterations)

    yz = np.transpose(out_xy, (1, 0, 2))
    out_yz = np.zeros_like(yz)
    for y in range(yz.shape[0]):
        out_yz[y] = cv2.dilate(yz[y], kernel_z, iterations=iterations)
    out_yz = np.transpose(out_yz, (1, 0, 2))

    xz = np.transpose(binary, (2, 1, 0))
    out_xz = np.zeros_like(xz)
    for x in range(xz.shape[0]):
        out_xz[x] = cv2.dilate(xz[x], kernel_z, iterations=iterations)
    out_xz = np.transpose(out_xz, (2, 1, 0))

    return np.maximum.reduce([out_xy, out_yz, out_xz])


def _crop_with_margin(
    mask: np.ndarray, margin: int
) -> tuple[Optional[np.ndarray], Optional[tuple[int, int]]]:
    """Crop a 3D mask to a bounding box in XY with an added margin.

    Args:
        mask: 3D binary mask (Z, Y, X).
        margin: Extra pixels added around the tight bounding box.

    Returns:
        (cropped_mask, (min_y, min_x)) or (None, None) if the mask is empty.
    """
    has_y = np.any(mask, axis=(0, 2))
    has_x = np.any(mask, axis=(0, 1))
    if not has_y.any() or not has_x.any():
        return None, None

    y_where = np.where(has_y)[0]
    x_where = np.where(has_x)[0]
    min_y, max_y = int(y_where[0]), int(y_where[-1])
    min_x, max_x = int(x_where[0]), int(x_where[-1])

    _, sy, sx = mask.shape
    min_y = max(min_y - margin, 0)
    max_y = min(max_y + margin, sy - 1)
    min_x = max(min_x - margin, 0)
    max_x = min(max_x + margin, sx - 1)

    return mask[:, min_y:max_y + 1, min_x:max_x + 1], (min_y, min_x)


def _reinsert_mask(
    original_shape: tuple[int, ...],
    dilated: np.ndarray,
    start: tuple[int, int],
) -> np.ndarray:
    """Place a cropped dilated mask back into the full-volume coordinate space.

    Args:
        original_shape: Shape of the output volume (Z, Y, X).
        dilated: Cropped dilated mask.
        start: (min_y, min_x) crop origin in the original volume.

    Returns:
        Reinsertion array of shape original_shape.
    """
    out = np.zeros(original_shape, dtype=dilated.dtype)
    min_y, min_x = start
    _, dy, dx = dilated.shape
    out[:, min_y:min_y + dy, min_x:min_x + dx] = dilated
    return out


def _first_contour(binary_slice: np.ndarray) -> Optional[np.ndarray]:
    """Return the largest contour from a 2D binary image, or None if none found."""
    contours, _ = cv2.findContours(binary_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def _mask_pixels(mask_slice: np.ndarray) -> list[tuple[int, int]]:
    """Return (y, x) coordinates of all non-zero pixels in a 2D mask slice."""
    ys, xs = np.where(mask_slice > 0)
    return list(zip(ys.tolist(), xs.tolist()))


def _mask_area(mask_slice: np.ndarray) -> float:
    """Return the pixel area of a binary 2D slice."""
    contours, _ = cv2.findContours(
        (mask_slice * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return float(cv2.contourArea(contours[0])) if contours else 0.0


def _normalise_relative_volumes(cell: PodosomeCellResult) -> None:
    """Normalise podosome volumes to [0, 1] relative to the range in this cell.

    Modifies podosome.relative_volume in-place for all podosomes in the cell.

    Args:
        cell: PodosomeCellResult whose podosomes will be modified.
    """
    vols = [p.volume for p in cell.podosomes.values()]
    if not vols:
        return
    lo, hi = min(vols), max(vols)
    for p in cell.podosomes.values():
        p.relative_volume = (p.volume - lo) / (hi - lo) if hi != lo else 1.0


def _build_label_map(
    cell: PodosomeCellResult,
    mask_shape: tuple[int, ...],
) -> np.ndarray:
    """Build a 3D label map from the dilated podosome masks.

    Each voxel holds a tuple of podosome IDs whose dilated masks cover that
    location, or None for background. Always returns an array of shape mask_shape
    so callers can safely index it regardless of whether any podosomes were found.

    Args:
        cell: Assembled PodosomeCellResult.
        mask_shape: Shape (Z, Y, X) of the original segmentation mask — defines
            the output array dimensions.

    Returns:
        np.ndarray of dtype=object with shape mask_shape.
    """
    label_map = np.empty(mask_shape, dtype=object)

    if not cell.podosomes:
        return label_map

    nz, ny, nx = label_map.shape
    for podosome_id, podosome in cell.podosomes.items():
        for z, slice_data in podosome.dilated_slices.items():
            for y, x in slice_data.pixels:
                if z < nz and y < ny and x < nx:
                    existing = label_map[z, y, x]
                    label_map[z, y, x] = (podosome_id,) if existing is None else tuple(sorted({*existing, podosome_id}))

    return label_map


def _build_topographic_map(
    mask_3d: np.ndarray,
    cell: PodosomeCellResult,
) -> np.ndarray:
    """Build a 3D heatmap encoding the relative z-height of each podosome voxel.

    Within a podosome's original z-extent, values range [0, 1]. Voxels in the
    dilated zone above/below receive extrapolated values outside this range.

    Args:
        mask_3d: Original 3D labelled mask (used for shape).
        cell: Assembled PodosomeCellResult.

    Returns:
        float32 array of shape mask_3d.shape.
    """
    topo = np.zeros_like(mask_3d, dtype=np.float32)
    counts = np.zeros_like(mask_3d, dtype=np.uint8)

    for podosome in cell.podosomes.values():
        # Only consider slices with actual pixels
        orig_zs = sorted(z for z, sd in podosome.slices.items() if sd.pixels)
        if not orig_zs:
            continue

        n = len(orig_zs)
        height_map = {z: (i + 1) / n for i, z in enumerate(orig_zs)}
        min_z, max_z = orig_zs[0], orig_zs[-1]

        for z, slice_data in podosome.dilated_slices.items():
            if not slice_data.pixels:
                continue
            if z in height_map:
                h = height_map[z]
            elif z > max_z:
                h = 1.0 + (z - max_z) / n
            elif z < min_z:
                h = -((min_z - z) / n)
            else:
                h = height_map[min_z]

            for y, x in slice_data.pixels:
                if z < topo.shape[0] and y < topo.shape[1] and x < topo.shape[2]:
                    topo[z, y, x] += h
                    counts[z, y, x] += 1

    valid = counts > 0
    topo[valid] /= counts[valid]
    return topo

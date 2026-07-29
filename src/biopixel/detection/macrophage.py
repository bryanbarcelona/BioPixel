"""MacrophageSegmentor — 2D macrophage cell detection and per-cell image cropping.

Detects macrophage cell boundaries in the max-intensity projection of a z-stack,
then yields per-cell cropped image tensors via blackout_non_mask_areas().
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Optional

import numpy as np

from biopixel.config import DetectionConfig
from biopixel.detection._image_utils import _extract_channel, _find_max_intensity_slice
from biopixel.detection.cellpose import CellposeSegmentor

_DEFAULT_MACROPHAGE_CANVAS: tuple[int, int] = (3000, 3000)
_DEFAULT_MACROPHAGE_DIAMETER: int = 700
_MACROPHAGE_FLOW_THRESHOLD: float = 0.4


class MacrophageSegmentor:
    """Detect macrophage cell boundaries and yield per-cell cropped images.

    Uses a 2D Cellpose model trained on macrophage morphology to segment cells
    from the max-intensity projection of a 3D z-stack. The resulting masks are
    used to isolate individual cells from the full image tensor via
    blackout_non_mask_areas().

    Attributes:
        masks: 2D uint16 segmentation mask where each integer > 0 identifies one cell.
    """

    def __init__(
        self,
        image_array: np.ndarray,
        channel: int = -1,
        only_center_mask: bool = False,
        config: Optional[DetectionConfig] = None,
        diameter: Optional[int] = None,
        min_canvas_size: Optional[tuple[int, int]] = None,
    ) -> None:
        """Initialise and run cell detection.

        Args:
            image_array: Input image in TZCYX (5D) or ZCYX (4D) format.
            channel: Channel index used for detection. -1 selects the last channel.
            only_center_mask: If True, keep only the cell mask closest to the image centre.
            config: Detection configuration; a macrophage-tuned default is used if not provided.
            diameter: Cell diameter override in pixels. Defaults to 700.
            min_canvas_size: Minimum canvas (H, W); input is zero-padded if smaller.
        """
        self._image_tensor = image_array
        self._channel = channel

        detection_config = config or DetectionConfig(
            model='macrophage',
            detection_channel=1,
            auxiliary_channel=0,
            diameter=diameter or _DEFAULT_MACROPHAGE_DIAMETER,
            flow_threshold=_MACROPHAGE_FLOW_THRESHOLD,
            cellprob_threshold=0.0,
            do_3d=False,
        )

        z_stack = _extract_channel(image_array, channel)
        image_2d = _find_max_intensity_slice(z_stack)

        segmentor = CellposeSegmentor(
            image_2d,
            config=detection_config,
            min_canvas_size=min_canvas_size or _DEFAULT_MACROPHAGE_CANVAS,
        )
        self.masks: np.ndarray = segmentor.segment()

        if only_center_mask:
            self.masks = self._reduce_to_centermost_mask(self.masks)

    def blackout_non_mask_areas(self) -> Generator[np.ndarray, None, None]:
        """Yield per-cell image tensors with all other cells blacked out.

        For each detected cell mask, zeros out all pixels outside the mask,
        then yields a tightly cropped sub-tensor containing only that cell.

        Yields:
            np.ndarray: Cropped multi-dimensional array (same dtype as input)
                containing one cell. Last two dimensions are Y, X.
        """
        for mask_id in np.unique(self.masks):
            if mask_id == 0:
                continue

            cell_mask = self.masks == mask_id
            ys, xs = np.where(cell_mask)
            if ys.size == 0 or xs.size == 0:
                continue

            min_y, max_y = int(ys.min()), int(ys.max())
            min_x, max_x = int(xs.min()), int(xs.max())

            masked = np.zeros_like(self._image_tensor)
            broadcast_mask = np.broadcast_to(
                cell_mask, self._image_tensor.shape[:-2] + cell_mask.shape[-2:]
            )
            masked[broadcast_mask] = self._image_tensor[broadcast_mask]

            yield masked[..., min_y:max_y + 1, min_x:max_x + 1]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _reduce_to_centermost_mask(self, segmentation: np.ndarray) -> np.ndarray:
        """Keep only the mask whose centroid is closest to the image centre.

        Args:
            segmentation: 2D labelled mask array.

        Returns:
            Binary mask array (uint16) containing only the centremost cell.
        """
        if segmentation.max() == 0:
            return segmentation

        centre = tuple(s // 2 for s in segmentation.shape)
        centre_label = segmentation[centre]

        if centre_label != 0:
            return (segmentation == centre_label).astype(np.uint16)

        coords = np.argwhere(segmentation > 0)
        distances = np.linalg.norm(coords - np.array(centre), axis=1)
        closest_label = segmentation[tuple(coords[np.argmin(distances)])]
        return (segmentation == closest_label).astype(np.uint16)

"""PodosomeSegmentor — 2D-to-3D podosome detection pipeline.

Applies CLAHE contrast enhancement to the max-intensity projection, runs a 2D
Cellpose pass to generate a tapered guidance mask, then runs a full 3D Cellpose
pass on the brightness-adjusted z-stack.
"""

from __future__ import annotations

import cv2
import numpy as np

from biopixel.config import DetectionConfig
from biopixel.detection._image_utils import _extract_channel, _find_max_intensity_slice
from biopixel.detection.cellpose import CellposeSegmentor

_CLAHE_CLIP_LIMIT: float = 20.0
_CLAHE_TILE_GRID: tuple[int, int] = (4, 4)
_CLAHE_NORMALIZE_LOWER: int = -21
_TAPER_MAX_STEPS: int = 10
_TAPER_BOTTOM_LIMIT: float = 0.1


class PodosomeSegmentor:
    """Two-stage Cellpose segmentor for podosome detection in 3D z-stacks.

    Stage 1: CLAHE enhancement → 2D Cellpose on the brightest z-slice →
             tapered brightness mask.
    Stage 2: Brightness-adjusted 3D Cellpose run on the full stack.

    Attributes:
        config_2d: DetectionConfig used for the initial 2D detection pass.
        config_3d: DetectionConfig used for the final 3D detection pass.
    """

    _CONFIG_2D = DetectionConfig(
        model='podosomes',
        detection_channel=1,
        auxiliary_channel=0,
        diameter=10,
        cellprob_threshold=-3.0,
        flow_threshold=0.9,
        do_3d=False,
    )

    _CONFIG_3D = DetectionConfig(
        model='podosomes',
        detection_channel=1,
        auxiliary_channel=0,
        diameter=10,
        flow_threshold=0.4,
        cellprob_threshold=0.0,
        do_3d=True,
    )

    def __init__(
        self,
        image_array: np.ndarray,
        channel: int = -1,
        config_2d: DetectionConfig | None = None,
        config_3d: DetectionConfig | None = None,
    ) -> None:
        """Initialise the segmentor with an image and optional config overrides.

        Args:
            image_array: Input image in TZCYX (5D) or ZCYX (4D) format.
            channel: Channel index for podosome detection. -1 selects the last channel.
            config_2d: Override for the 2D detection pass. Uses class defaults if not provided.
            config_3d: Override for the 3D detection pass. Uses class defaults if not provided.
        """
        self._z_stack = _extract_channel(image_array, channel)
        self.config_2d = config_2d or self._CONFIG_2D
        self.config_3d = config_3d or self._CONFIG_3D

    def segment(self) -> np.ndarray:
        """Run the full 2D-guided 3D segmentation pipeline.

        Returns:
            uint16 3D segmentation mask (Z, Y, X) with one integer per detected podosome.
        """
        image_2d = _find_max_intensity_slice(self._z_stack)
        image_2d_enhanced = self._apply_clahe(image_2d)

        masks_2d = CellposeSegmentor(image_2d_enhanced, config=self.config_2d).segment()
        tapered = self._apply_taper(masks_2d)
        adjusted_3d = self._adjust_brightness_3d(self._z_stack, tapered)

        return CellposeSegmentor(adjusted_3d, config=self.config_3d).segment()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE contrast enhancement to a 2D or 3D image.

        Converts to uint8, applies CLAHE slice-by-slice, and normalises the output.

        Args:
            image: 2D (Y, X) or 3D (Z, Y, X) grayscale array.

        Returns:
            CLAHE-enhanced array of the same shape.
        """
        if image.ndim == 2:
            image = image[np.newaxis]  # treat as single-slice z-stack

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        clahe = cv2.createCLAHE(
            clipLimit=_CLAHE_CLIP_LIMIT,
            tileGridSize=_CLAHE_TILE_GRID,
        )
        equalized = np.zeros_like(image)
        for z in range(image.shape[0]):
            sl = image[z]
            if sl.ndim == 3 and sl.shape[2] == 3:
                sl = cv2.cvtColor(sl, cv2.COLOR_BGR2GRAY)
            eq = clahe.apply(sl)
            eq = cv2.normalize(eq, None, _CLAHE_NORMALIZE_LOWER, 255, cv2.NORM_MINMAX)
            equalized[z] = eq

        return np.squeeze(equalized)

    def _apply_taper(
        self,
        mask: np.ndarray,
        max_steps: int = _TAPER_MAX_STEPS,
        bottom_limit: float = _TAPER_BOTTOM_LIMIT,
    ) -> np.ndarray:
        """Create a soft-edged guidance mask by iterative dilation with decaying values.

        Starting from the binary mask foreground (value = 1), each successive dilation
        ring receives a geometrically decreasing value down to bottom_limit.

        Args:
            mask: 2D binary mask from the 2D Cellpose detection.
            max_steps: Number of dilation iterations.
            bottom_limit: Value assigned to the outermost dilation ring.

        Returns:
            2D float array of the same shape as mask.
        """
        tapered = mask.astype(bool).astype(float)
        values = np.geomspace(1.0, bottom_limit, max_steps + 1)
        kernel = np.ones((3, 3), np.uint8)

        for step in range(1, max_steps + 1):
            dilated = cv2.dilate(tapered, kernel, iterations=1)
            ring = np.where(tapered > 0, 0.0, dilated)
            ring = np.where(ring > 0, values[step], ring)
            tapered = np.maximum(tapered, ring)

        return tapered

    def _adjust_brightness_3d(
        self,
        image_3d: np.ndarray,
        tapered: np.ndarray,
        scale_to_slice_mean: bool = False,
    ) -> np.ndarray:
        """Modulate 3D image brightness using the tapered guidance mask.

        Each z-slice is multiplied by the tapered mask, optionally scaled by the
        relative mean intensity of that slice.

        Args:
            image_3d: 3D array (Z, Y, X).
            tapered: 2D float mask of the same (Y, X) dimensions.
            scale_to_slice_mean: If True, further scale each slice by its relative
                mean intensity.

        Returns:
            Brightness-adjusted 3D array of the same shape.
        """
        out = np.zeros_like(image_3d)
        t_min, t_max = float(tapered.min()), float(tapered.max())

        if scale_to_slice_mean:
            slice_means = np.mean(image_3d, axis=(1, 2))
            max_mean = np.max(slice_means)
            factors = slice_means / max_mean if max_mean > 0 else np.ones_like(slice_means)
        else:
            factors = np.ones(image_3d.shape[0])

        for z in range(image_3d.shape[0]):
            scaled_taper = np.interp(tapered, [t_min, t_max], [t_min, factors[z]])
            out[z] = image_3d[z] * scaled_taper

        return out

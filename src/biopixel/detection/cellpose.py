"""CellposeSegmentor — thin wrapper around Cellpose model inference.

Handles channel extraction, optional canvas padding for small images, and
returns segmentation masks in uint16. All configuration is injected via
DetectionConfig.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from cellpose import models

from biopixel.config import DetectionConfig
from biopixel.detection._image_utils import _extract_channel


class CellposeSegmentor:
    """Thin wrapper around a Cellpose model for single-channel segmentation.

    Extracts the target channel, optionally pads the image to a minimum canvas
    size, runs Cellpose inference, and trims the result back to the original
    dimensions.

    Attributes:
        config: Frozen detection configuration injected at construction.
    """

    def __init__(
        self,
        image_array: np.ndarray,
        config: DetectionConfig | None = None,
        min_canvas_size: Optional[tuple[int, int]] = None,
    ) -> None:
        """Initialise the segmentor.

        Args:
            image_array: Input image in TZCYX (5D), ZCYX (4D), or lower-dimensional format.
            config: Detection configuration. Defaults to DetectionConfig() if not provided.
            min_canvas_size: (height, width) minimum canvas; image is zero-padded if smaller.
        """
        self.config = config or DetectionConfig()

        self._channel_tensor = _extract_channel(image_array, self.config.detection_channel - 1)
        self._original_shape = self._channel_tensor.shape
        self._min_canvas_size = min_canvas_size

        if min_canvas_size is not None:
            self._channel_tensor = self._pad_to_min_canvas(self._channel_tensor, min_canvas_size)

    def segment(self, **override_kwargs: object) -> np.ndarray:
        """Run Cellpose inference and return the segmentation mask.

        Args:
            **override_kwargs: Optional parameter overrides applied on top of the
                stored config (e.g. flow_threshold=0.3).

        Returns:
            uint16 segmentation mask with the same spatial dimensions as the input.
        """
        cfg = self.config
        flow_threshold = float(override_kwargs.get('flow_threshold', cfg.flow_threshold))
        cellprob_threshold = float(override_kwargs.get('cellprob_threshold', cfg.cellprob_threshold))
        diameter = int(override_kwargs.get('diameter', cfg.diameter))
        do_3d = bool(override_kwargs.get('do_3d', cfg.do_3d))
        min_size = int(override_kwargs.get('min_size', cfg.min_size))

        model = models.CellposeModel(
            gpu=cfg.use_gpu,
            pretrained_model=str(cfg.model_path),
        )

        effective_diameter = diameter if diameter != 0 else model.diam_labels
        masks, _flows, _styles = model.eval(
            self._channel_tensor,
            channels=[cfg.detection_channel, cfg.auxiliary_channel],
            diameter=effective_diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            do_3D=do_3d,
            min_size=min_size,
        )

        masks = masks.astype(np.uint16)
        return self._trim_to_original(masks)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _pad_to_min_canvas(self, image: np.ndarray, min_size: tuple[int, int]) -> np.ndarray:
        """Zero-pad an image symmetrically to reach the minimum canvas size.

        Args:
            image: Input array of any dimensionality.
            min_size: (min_height, min_width) target canvas.

        Returns:
            Padded array; unchanged if already at or above the minimum size.
        """
        h, w = image.shape[-2], image.shape[-1]
        min_h, min_w = min_size

        if h >= min_h and w >= min_w:
            return image

        pad_h = max(0, (min_h - h) // 2)
        pad_w = max(0, (min_w - w) // 2)

        padding = [(0, 0)] * (image.ndim - 2) + [(pad_h, pad_h), (pad_w, pad_w)]
        return np.pad(image, padding, mode='constant', constant_values=0)

    def _trim_to_original(self, image: np.ndarray) -> np.ndarray:
        """Remove padding added by _pad_to_min_canvas.

        Args:
            image: Potentially padded output array.

        Returns:
            Array trimmed back to the original spatial dimensions.
        """
        if self._min_canvas_size is None:
            return image

        orig_h, orig_w = self._original_shape[-2], self._original_shape[-1]
        h, w = image.shape[-2], image.shape[-1]
        pad_h = (h - orig_h) // 2
        pad_w = (w - orig_w) // 2

        slices = [slice(None)] * (image.ndim - 2) + [
            slice(pad_h, pad_h + orig_h),
            slice(pad_w, pad_w + orig_w),
        ]
        return image[tuple(slices)]

"""PlaSignalMapper — maps detected PLA signals onto podosome geometry.

Orchestrates podosome segmentation, PLA signal detection, and spatial mapping
for a single cell image tensor. Returns the set of annotated Signal objects ready
for aggregation into experiment-level results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from biopixel.config import (
    PODOSOME_SIZE_UM,
    RESOLUTION_XY,
    RESOLUTION_Z,
    DetectionConfig,
)
from biopixel.detection._signals import PlaSignalFinder
from biopixel.detection.podosome._assembler import Podosome3DAssembler
from biopixel.detection.podosome._segmentor import PodosomeSegmentor
from biopixel.models.podosome import Podosome, PodosomeCellResult
from biopixel.models.signal import Signal


@dataclass
class PlaSignalMapper:
    """Map PLA signals to podosome spatial coordinates within one cell.

    Performs the full per-cell analysis pipeline:
    1. Segment podosomes in 3D.
    2. Detect PLA fluorescent puncta.
    3. Assign each signal to its closest overlapping podosome (or mark it
       as non-podosome-associated).
    4. Record the relative z-height from the podosome topographic map.

    Attributes:
        image_data: 5D cell image tensor (T, Z, C, Y, X).
        control: Mark all signals as control-condition if True.
        podosome_channel: Channel index for podosome detection.
        signal_channel: Channel index for PLA signal detection.
        podosome_config: Optional DetectionConfig override for podosome segmentation.
    """

    image_data: np.ndarray
    control: bool = False
    podosome_channel: int = -1
    signal_channel: int = 0
    podosome_config: Optional[DetectionConfig] = None

    # Set after analyze() is called
    _signals: list[Signal] = field(default_factory=list, init=False, repr=False)
    _individual_podosomes: dict[int, Podosome] = field(default_factory=dict, init=False, repr=False)
    _dilated_mask: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _label_map: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _topographic_map: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def analyze(self) -> list[Signal]:
        """Run the full per-cell analysis pipeline.

        Returns:
            List of Signal objects, each annotated with podosome association,
            closest podosome ID, distance, relative height, and control status.
        """
        self._detect_podosomes()
        self._detect_signals()
        self._assign_control_status()
        self._map_signals_to_podosomes()
        return self._signals

    @property
    def signals(self) -> list[Signal]:
        """All detected signals (populated after analyze())."""
        return self._signals

    @property
    def podosomes(self) -> dict[int, Podosome]:
        """Per-podosome geometry assembled during the last analyze() call.

        Returns:
            Dict mapping podosome ID to Podosome, empty when no podosomes were
            detected. Always populated after analyze() completes.

        Raises:
            RuntimeError: If called before analyze().
        """
        if self._dilated_mask is None:
            raise RuntimeError("'podosomes' must be accessed after analyze() is called.")
        return self._individual_podosomes

    @property
    def dilated_mask(self) -> np.ndarray:
        """3D binary dilated podosome mask (Z, H, W) from the last analyze() call.

        Returns:
            uint8 array of shape (Z, H, W) where non-zero voxels belong to at
            least one dilated podosome region.

        Raises:
            RuntimeError: If called before analyze().
        """
        if self._dilated_mask is None:
            raise RuntimeError("'dilated_mask' must be accessed after analyze() is called.")
        return self._dilated_mask

    @property
    def podosome_associated_count(self) -> int:
        """Number of signals co-localising with a podosome domain."""
        return sum(1 for s in self._signals if s.podosome_associated)

    @property
    def non_podosome_associated_count(self) -> int:
        """Number of signals not co-localising with any podosome."""
        return len(self._signals) - self.podosome_associated_count

    @property
    def podosome_associated_signals(self) -> list[Signal]:
        """Signals that overlap a podosome domain."""
        return [s for s in self._signals if s.podosome_associated]

    # ------------------------------------------------------------------
    # Private pipeline steps
    # ------------------------------------------------------------------

    def _detect_podosomes(self) -> None:
        """Segment podosomes and build the 3D assembler output."""
        mask_3d = PodosomeSegmentor(
            self.image_data,
            channel=self.podosome_channel,
            config_2d=self.podosome_config,
        ).segment()

        assembler = Podosome3DAssembler(
            mask_3d=mask_3d,
            size_um=PODOSOME_SIZE_UM,
            resolution_xy=RESOLUTION_XY,
            resolution_z=RESOLUTION_Z,
        )
        cell_result = assembler.assemble()

        self._individual_podosomes = cell_result.podosomes
        self._dilated_mask = assembler.dilated_masks
        self._label_map = assembler.label_map
        self._topographic_map = assembler.topographic_map

    def _detect_signals(self) -> None:
        """Detect PLA puncta in the signal channel."""
        self._signals = PlaSignalFinder(self.image_data, channel=self.signal_channel).find()

    def _assign_control_status(self) -> None:
        """Propagate the experiment-level control flag to all signals."""
        for s in self._signals:
            s.is_control = self.control

    def _map_signals_to_podosomes(self) -> None:
        """Annotate each signal with podosome association, distance, and height."""
        if self._label_map is None or self._topographic_map is None:
            return
        # Guard: no podosomes detected → label_map may be all-None but still 3D;
        # signals remain non-podosome-associated (default).
        if self._label_map.ndim < 3 or self._label_map.size == 0:
            return

        depth = self._label_map.shape[0]
        height = self._label_map.shape[1]
        width = self._label_map.shape[2]

        for signal in self._signals:
            if signal.center is None or signal.z is None:
                continue

            x, y, z = signal.center[0], signal.center[1], signal.z

            # Assign podosome association from the label map
            if 0 <= z < depth and 0 <= y < height and 0 <= x < width:
                label = self._label_map[z, y, x]
                signal.podosome_associated = label is not None
                signal.podosome_label = label  # may be a tuple of IDs at this point
            else:
                signal.podosome_associated = False

            # Find the single closest podosome and record distance
            if signal.podosome_associated and signal.podosome_label is not None:
                podo_ids = (
                    signal.podosome_label
                    if isinstance(signal.podosome_label, tuple)
                    else (signal.podosome_label,)
                )
                signal_pos = np.array([x, y, z], dtype=float)
                best_dist, best_id = float('inf'), None

                for pid in podo_ids:
                    podo = self._individual_podosomes.get(pid)
                    if podo is None or podo.centroid is None:
                        continue
                    dist = float(np.linalg.norm(signal_pos - np.array(podo.centroid)))
                    if dist < best_dist:
                        best_dist = dist
                        best_id = pid

                if best_id is not None:
                    signal.podosome_label = best_id
                    signal.distance_to_podosome = best_dist
                else:
                    signal.podosome_associated = False

            # Assign relative height from the topographic map
            if 0 <= z < self._topographic_map.shape[0] and \
               0 <= y < self._topographic_map.shape[1] and \
               0 <= x < self._topographic_map.shape[2]:
                signal.relative_signal_height = float(self._topographic_map[z, y, x])

"""RadialProfiler — Numba-JIT 3D radial intensity profiling around podosome centroids.

Extracts averaged radial intensity profiles per podosome across all z-slices,
then interpolates to a fixed z-resolution for cross-experiment comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from numba import jit, prange

from biopixel.config import RADIAL_DIRECTIONS, RADIAL_INTERPOLATION_Z, RADIAL_SAMPLES
from biopixel.models.podosome import Podosome, PodosomeCellResult


@dataclass
class RadialProfiler:
    """Extract and average 3D radial intensity profiles for all podosomes in a cell.

    For each podosome, builds a master contour from its dilated z-slices, then
    samples radial intensity in RADIAL_DIRECTIONS angular directions across all z-
    slices, interpolates to RADIAL_INTERPOLATION_Z z-levels, and averages across
    directions to yield one profile per podosome.

    All profiles are then averaged to produce the cell-level mean radial profile.

    Attributes:
        image_data: 5D cell image tensor (T, Z, C, Y, X).
        podosome_cell: Assembled podosome result for this cell.
        channel_index: Channel to profile.
    """

    image_data: np.ndarray
    podosome_cell: PodosomeCellResult
    channel_index: int = 0

    @property
    def podosome_count(self) -> int:
        """Number of podosomes available for profiling."""
        return len(self.podosome_cell.podosomes)

    def analyze(self) -> tuple[np.ndarray, int]:
        """Extract radial profiles and return the cell-level mean profile.

        Returns:
            Tuple of (mean_profile, total_radial_samples_count).
            mean_profile is a 2D array of shape (RADIAL_INTERPOLATION_Z, RADIAL_SAMPLES)
            averaged across all podosomes, or an empty array if no profiles were found.
        """
        channel_data = self._extract_channel()
        profiles: list[np.ndarray] = []
        total_samples = 0

        for podosome in self.podosome_cell.podosomes.values():
            profile = self._profile_podosome(podosome, channel_data)
            if profile is not None:
                profiles.append(profile)
                total_samples += profile.shape[0] * RADIAL_DIRECTIONS

        if not profiles:
            return np.array([]), 0

        return np.mean(np.array(profiles), axis=0), total_samples

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_channel(self) -> np.ndarray:
        """Return the (Z, Y, X) channel data slice from the 5D tensor.

        Returns:
            3D array (Z, Y, X) for self.channel_index.
        """
        return self.image_data[0, :, self.channel_index, :, :]

    def _profile_podosome(
        self,
        podosome: Podosome,
        channel_data: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Extract the averaged radial profile for one podosome.

        Args:
            podosome: Podosome object with dilated slice data.
            channel_data: 3D array (Z, Y, X) of the target channel.

        Returns:
            2D profile array of shape (RADIAL_INTERPOLATION_Z, RADIAL_SAMPLES),
            or None if no valid contour could be constructed.
        """
        contour = self._build_master_contour(podosome, channel_data.shape)
        if contour is None:
            return None

        all_z_profiles = self._extract_all_z_profiles(channel_data, contour, podosome.centroid)
        filtered = self._filter_empty_slices(all_z_profiles, podosome)
        return self._interpolate_to_target_z(filtered)

    def _build_master_contour(
        self,
        podosome: Podosome,
        image_shape: tuple[int, ...],
    ) -> Optional[np.ndarray]:
        """Build a 2D projection contour from all dilated slices of the podosome.

        Accumulates all dilated pixel positions into a 2D mask and returns the
        largest contour found in that mask.

        Args:
            podosome: Podosome with dilated_slices data.
            image_shape: Shape tuple (Z, Y, X) of the target image.

        Returns:
            cv2 contour array (N, 1, 2) or None if no contour is found.
        """
        height, width = image_shape[1], image_shape[2]
        mask = np.zeros((height, width), dtype=np.uint8)

        for slice_data in podosome.dilated_slices.values():
            if not slice_data.pixels:
                continue
            for y, x in slice_data.pixels:
                if 0 <= x < width and 0 <= y < height:
                    mask[y, x] = 255

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea)

    def _extract_all_z_profiles(
        self,
        image_data: np.ndarray,
        contour: np.ndarray,
        centroid: Optional[tuple[float, float, float]],
        num_directions: int = RADIAL_DIRECTIONS,
        num_samples: int = RADIAL_SAMPLES,
    ) -> np.ndarray:
        """Compute radial profiles for all z-slices and average across directions.

        Args:
            image_data: 3D array (Z, Y, X).
            contour: Master 2D podosome contour.
            centroid: (x, y, z) podosome centroid.
            num_directions: Angular sampling resolution.
            num_samples: Radial distance samples per direction.

        Returns:
            2D array of shape (Z, num_samples) — mean profile per z-slice.
        """
        if centroid is None:
            return np.array([])
        cx, cy = float(centroid[0]), float(centroid[1])
        all_profiles: list[np.ndarray] = []

        for z in range(image_data.shape[0]):
            profiles = _get_slice_profiles(contour, (cx, cy), image_data, z, num_directions, num_samples)
            all_profiles.append(profiles)

        return np.mean(np.stack(all_profiles), axis=1)

    @staticmethod
    def _filter_empty_slices(profiles: np.ndarray, podosome: Podosome) -> np.ndarray:
        """Remove z-indices where the podosome has no dilated pixels.

        Args:
            profiles: 2D array (Z, num_samples).
            podosome: Podosome whose dilated_slices define valid z positions.

        Returns:
            Filtered profile array.
        """
        empty_z = [z for z, sd in podosome.dilated_slices.items() if not sd.pixels]
        if not empty_z:
            return profiles
        valid = ~np.isin(np.arange(profiles.shape[0]), empty_z)
        return profiles[valid]

    @staticmethod
    def _interpolate_to_target_z(data: np.ndarray, target_z: int = RADIAL_INTERPOLATION_Z) -> np.ndarray:
        """Interpolate profiles from the native Z count to target_z levels.

        Args:
            data: 2D profile array (Z_native, num_samples).
            target_z: Desired number of z-levels after interpolation.

        Returns:
            2D array of shape (target_z, num_samples).
        """
        if data.ndim < 2 or data.shape[0] == 0:
            return np.array([])
        native_z = data.shape[0]
        new_z = np.linspace(0, native_z - 1, target_z)
        return np.array([
            np.interp(new_z, np.arange(native_z), data[:, col])
            for col in range(data.shape[1])
        ]).T


# ---------------------------------------------------------------------------
# Numba-JIT kernel (module-level for AOT compilation)
# ---------------------------------------------------------------------------

@jit(nopython=True, parallel=True)
def _get_slice_profiles(
    contour: np.ndarray,
    centroid: tuple[float, float],
    image_data: np.ndarray,
    z: int,
    num_directions: int,
    num_samples: int,
) -> np.ndarray:
    """Numba-JIT radial profile extraction for one z-slice.

    Samples pixel intensities along num_directions angular directions from the
    podosome centroid out to the minimum contour distance, interpolates to
    num_samples points, and returns the profiles matrix.

    Args:
        contour: cv2 contour array (N, 1, 2).
        centroid: (x, y) podosome centroid coordinates.
        image_data: 3D array (Z, Y, X).
        z: Current z-slice index.
        num_directions: Angular sampling resolution.
        num_samples: Radial distance samples per direction.

    Returns:
        2D float64 array of shape (num_directions, num_samples).
    """
    height, width = image_data.shape[1], image_data.shape[2]
    profiles = np.zeros((num_directions, num_samples), dtype=np.float64)

    cx, cy = centroid[0], centroid[1]
    distances = np.array([
        np.sqrt((p[0][0] - cx) ** 2 + (p[0][1] - cy) ** 2)
        for p in contour
    ])
    max_dist = np.min(distances) if len(distances) > 0 else 0.0

    if max_dist <= 0.0:
        return profiles

    old_dists = np.linspace(0.0, max_dist, num_samples)

    for angle in prange(num_directions):
        theta = np.radians(float(angle))
        dx = np.cos(theta)
        dy = np.sin(theta)
        radial_vals = np.zeros(num_samples)

        for j in prange(num_samples):
            dist = (j / (num_samples - 1)) * max_dist
            xi = int(cx + dist * dx)
            yi = int(cy + dist * dy)
            if 0 <= xi < width and 0 <= yi < height:
                radial_vals[j] = image_data[z, yi, xi]

        if np.any(radial_vals):
            profiles[angle, :] = np.interp(
                old_dists,
                np.linspace(0.0, max_dist, num_samples),
                radial_vals,
            )

    return profiles

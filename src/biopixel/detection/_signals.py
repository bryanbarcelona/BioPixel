"""PlaSignalFinder — multi-stage detection of PLA fluorescent puncta.

All 10 nested closures from the original SignalDetector.detect() have been lifted
to private methods to enable independent testing and future reuse.

Detection pipeline (see _run_detection_stages):
  1. Initial broad detection on the max projection.
  2. Strict high-intensity detection on the masked projection.
  3. Blurred detection for faint residuals.
  4. Interval-thresholded detection per z-slice.
  5. Non-strict detection on median-blurred remainder.
  6. Peak-based detection on the average projection.
  7. Z-coordinate assignment to all accumulated signals.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Generator
from typing import Optional

import cv2
import numpy as np
from skimage.feature import peak_local_max

from biopixel.detection._image_utils import _extract_channel
from biopixel.models.signal import Signal

# ---------------------------------------------------------------------------
# Module-level constants (formerly magic numbers)
# ---------------------------------------------------------------------------
_PERCENTILE_THRESHOLD: int = 93
_INTERVAL_START_FRACTION: float = 0.4
_INTERVAL_INCREMENT: int = 10
_CIRCULARITY_THRESHOLD: float = 0.7
_DEFAULT_ALLOWED_RADIUS: int = 8
_BLUR_KERNEL: tuple[int, int] = (3, 3)
_CONTOUR_EPSILON_FACTOR: float = 0.04
_PEAK_RADIUS: int = 5
_PEAK_CIRCLE_AREA: float = 79.0       # ≈ π * 5²
_PEAK_CIRCLE_PERIMETER: float = 31.415  # ≈ 2π * 5
_PEAK_COLOR: tuple[int, int, int] = (127, 127, 255)
_Z_ASSIGN_RADIUS: int = 5
_MIN_PEAK_DISTANCE: int = 5
_STRICT_THRESHOLD: int = int(255 * 4 / 5)  # max_value - 5 approximated below per-call
_BLURRED_THRESHOLD: int = 50


class PlaSignalFinder:
    """Multi-stage PLA signal detector operating on 2D maximum and average projections.

    Extracts the target channel from a 5D/4D image, computes projection images and
    a 93rd-percentile thresholded stack, then runs a six-stage detection pipeline
    before assigning Z coordinates to each detected signal.

    Attributes:
        channel: Channel index used for signal detection.
    """

    def __init__(self, image_array: np.ndarray, channel: int = 0) -> None:
        """Initialise with a multi-dimensional image array.

        Args:
            image_array: TZCYX (5D) or ZCYX (4D) image.
            channel: Zero-based index of the PLA signal channel.
        """
        self.channel = channel
        self._image_data = image_array
        self._stack = _extract_channel(image_array, channel)

        # Match original Projection.projection() behaviour: cast to uint8 so
        # downstream cv2 thresholding operates in [0, 255] range.
        max_proj = np.max(self._stack, axis=0).astype(np.uint8)
        avg_proj = np.mean(self._stack, axis=0).astype(np.uint8)

        self._max_value = float(np.max(max_proj))
        self._percentile = float(np.percentile(max_proj, _PERCENTILE_THRESHOLD))
        self._thresholding_intervals = self._build_thresholding_intervals()
        self._thresholded_stack = self._build_thresholded_stack(max_proj)
        self._max_projection = np.max(self._thresholded_stack, axis=0)
        self._avg_projection = avg_proj

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def find(self) -> list[Signal]:
        """Run the full detection pipeline and return all found PLA signals.

        Returns:
            List of Signal objects with filled geometry attributes and z coordinates.
        """
        return self._run_detection_stages()

    # ------------------------------------------------------------------
    # Pipeline stages (formerly nested closures in detect())
    # ------------------------------------------------------------------

    def _run_detection_stages(self) -> list[Signal]:
        """Orchestrate all detection passes and return the combined signal list."""
        max_proj = self._max_projection

        # Stage 1: broad initial detection
        initial = self._detect_at_threshold(
            max_proj,
            color=(255, 0, 255),
            threshold=self._percentile,
            circularity_threshold=_CIRCULARITY_THRESHOLD,
        )
        masked_proj = self._apply_signal_mask(max_proj, initial)
        masked_stack = self._apply_signal_mask(self._thresholded_stack, initial)

        # Stage 2: strict high-intensity detection
        stricter = self._detect_at_threshold(
            masked_proj,
            color=(255, 255, 0),
            threshold=int(self._max_value - 5),
            strict=True,
            min_contour_area=2,
            circularity_threshold=_CIRCULARITY_THRESHOLD,
        )
        masked_proj = self._apply_signal_mask(masked_proj, stricter)
        masked_stack = self._apply_signal_mask(masked_stack, stricter)
        initial.extend(stricter)

        # Stage 3: blurred detection
        blurred_proj = self._blur_iterative(masked_proj, iterations=5)
        blurred = self._detect_at_threshold(
            blurred_proj,
            color=(0, 255, 255),
            threshold=_BLURRED_THRESHOLD,
            strict=True,
            min_contour_area=2,
            circularity_threshold=_CIRCULARITY_THRESHOLD,
        )
        masked_proj = self._apply_signal_mask(blurred_proj, blurred)
        masked_stack = self._apply_signal_mask(masked_stack, blurred, threshold=_BLURRED_THRESHOLD)
        initial.extend(blurred)

        # Stage 4: interval-threshold detection per z-slice
        layer_signals = self._detect_at_threshold(
            masked_stack,
            adjust_min_radius=_PEAK_RADIUS,
            color=(0, 255, 0),
            allowed_radius=None,
            exclude_pinched_signals=False,
            use_threshold_intervals=True,
        )
        filtered_layer = self._filter_by_radius(layer_signals)
        masked_proj = self._apply_signal_mask(masked_proj, filtered_layer, threshold=_BLURRED_THRESHOLD)
        masked_stack = self._apply_signal_mask(masked_stack, filtered_layer, threshold=_BLURRED_THRESHOLD)
        initial.extend(filtered_layer)

        # Stage 5: non-strict detection on median-blurred remainder
        binarized = np.where(masked_proj != 0, 255, masked_proj)
        median_blurred = cv2.medianBlur(binarized, 5)
        non_strict = self._detect_at_threshold(
            median_blurred,
            color=(0, 0, 255),
            threshold=_BLURRED_THRESHOLD,
            strict=False,
            min_contour_area=1,
            circularity_threshold=_CIRCULARITY_THRESHOLD,
        )
        large_non_strict = self._filter_by_radius(non_strict, min_radius=10)
        small_non_strict = self._filter_by_radius(non_strict, max_radius=10)
        initial.extend(small_non_strict)

        # Stage 6: peak detection on the average projection
        masked_avg = self._apply_signal_mask(self._avg_projection, large_non_strict, use_circle=False)
        blurred_avg = self._blur_iterative(masked_avg, iterations=5)
        peak_signals = self._detect_at_threshold(blurred_avg, use_peak_detection_only=True)
        initial.extend(peak_signals)

        # Assign z coordinates to all accumulated signals
        return self._assign_z_coordinate(initial, self._stack)

    # ------------------------------------------------------------------
    # Private helpers (lifted from nested closures)
    # ------------------------------------------------------------------

    def _build_thresholding_intervals(self) -> list[tuple[int, int]]:
        """Build a list of (start, max_value) thresholding windows.

        Starts at 40% of the maximum and steps up by INTERVAL_INCREMENT
        until the maximum is reached.

        Returns:
            List of (lower_bound, upper_bound) tuples.
        """
        start = int(self._max_value * _INTERVAL_START_FRACTION)
        intervals: list[tuple[int, int]] = []
        while start < self._max_value:
            intervals.append((start, int(self._max_value)))
            start += _INTERVAL_INCREMENT
        return intervals

    def _build_thresholded_stack(self, max_proj: np.ndarray) -> np.ndarray:
        """Mask the z-stack to retain only the 93rd-percentile-bright regions.

        Args:
            max_proj: 2D max projection of the channel stack.

        Returns:
            3D stack where voxels below the percentile threshold are zeroed.
        """
        blurred = cv2.GaussianBlur(max_proj, _BLUR_KERNEL, 0)
        binary = np.where(blurred <= self._percentile, 0, 255)
        masked = self._stack.copy()
        for z in range(masked.shape[0]):
            masked[z][binary == 0] = 0
        return masked

    def _measure_contour(
        self,
        contour: np.ndarray,
        image: np.ndarray,
        adjust_min_radius: Optional[int] = None,
    ) -> Signal:
        """Compute geometric descriptors for a single contour and return a Signal.

        Args:
            contour: cv2 contour array (N, 1, 2).
            image: Grayscale image used for local maxima detection.
            adjust_min_radius: If set, override the radius if it falls below this value.

        Returns:
            Populated Signal with area, perimeter, circularity, and local maxima.
        """
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = (4 * math.pi * area) / (perimeter ** 2) if perimeter != 0 else 0.0
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        ix, iy, inscribed_r = self._inscribed_circle_radius(contour)

        radius = int(radius)
        if adjust_min_radius is not None and radius < adjust_min_radius:
            radius = adjust_min_radius

        circle_area = math.pi * radius ** 2
        ratio_area = area / circle_area if circle_area > 0 else 0.0
        ratio_perim = perimeter / (2 * math.pi * radius) if radius > 0 else 0.0

        center = (int(cx), int(cy))
        mask = np.zeros_like(image)
        cv2.circle(mask, center, radius, 255, -1)
        roi = cv2.bitwise_and(image, mask)
        blurred_roi = cv2.GaussianBlur(roi, (5, 5), 0)
        local_max_raw = cv2.dilate(blurred_roi, np.ones((3, 3), np.uint8))
        max_ys, max_xs = np.where((blurred_roi == local_max_raw) & (blurred_roi > 0))
        local_maxima = list(zip(max_xs.tolist(), max_ys.tolist()))

        return Signal(
            center=center,
            radius=radius,
            center_inside=(int(ix), int(iy)),
            radius_inside=int(inscribed_r),
            minor=radius,
            area_contour=float(area),
            area_circle=float(circle_area),
            area_ratio=ratio_area,
            perimeter=float(perimeter),
            perimeter_ratio=ratio_perim,
            orientation=None,
            coordinates=contour,
            local_maxima=local_maxima,
            is_valid=True,
        )

    @staticmethod
    def _inscribed_circle_radius(contour: np.ndarray) -> tuple[float, float, float]:
        """Approximate the largest inscribed circle centre and radius for a contour.

        Args:
            contour: cv2 contour array (N, 1, 2).

        Returns:
            (cx, cy, radius) of the approximate largest inscribed circle.
        """
        hull = cv2.convexHull(contour)
        best_c = (0.0, 0.0)
        best_r = 0.0
        for i in range(len(hull)):
            pt = tuple(hull[i][0])
            dists = np.linalg.norm(contour - np.array(pt), axis=2)
            r = float(np.max(dists))
            if r > best_r:
                best_r = r
                best_c = (float(pt[0]), float(pt[1]))
        return best_c[0], best_c[1], best_r

    def _validate_signals(
        self,
        signals: list[Signal],
        circularity_threshold: Optional[float] = None,
        allowed_radius: Optional[int] = None,
        strict: bool = False,
        check_local_maxima: bool = True,
        exclude_pinched_signals: bool = False,
    ) -> list[Signal]:
        """Apply geometric filters to reject invalid signals.

        Args:
            signals: Candidate signals to filter.
            circularity_threshold: Minimum area_ratio and perimeter_ratio.
            allowed_radius: Signals with radius >= this value are rejected.
            strict: If True, drop signals marked is_valid=False; otherwise keep all.
            check_local_maxima: Reject signals with more than one local maximum.
            exclude_pinched_signals: Reject non-convex (pinched) contours.

        Returns:
            Filtered list of Signal objects.
        """
        validated: list[Signal] = []
        for s in signals:
            if allowed_radius is not None and s.radius is not None and s.radius >= allowed_radius:
                s.is_valid = False

            if circularity_threshold is not None:
                if s.area_ratio is not None and s.area_ratio <= circularity_threshold:
                    s.is_valid = False
                if s.perimeter_ratio is not None and s.perimeter_ratio <= circularity_threshold:
                    s.is_valid = False

            if exclude_pinched_signals and s.coordinates is not None:
                eps = _CONTOUR_EPSILON_FACTOR * cv2.arcLength(s.coordinates, True)
                approx = cv2.approxPolyDP(s.coordinates, eps, True)
                s.pinched = not cv2.isContourConvex(approx)
                s.is_valid = not s.pinched
            elif check_local_maxima:
                s.is_valid = len(s.local_maxima or []) <= 1

            if not strict or s.is_valid:
                validated.append(s)
        return validated

    def _extract_from_threshold(
        self,
        image: np.ndarray,
        min_contour_area: int = 4,
        max_contour_area: int = 30,
        circularity_threshold: Optional[float] = None,
        color: Optional[tuple[int, int, int]] = (255, 255, 255),
        threshold: int = 0,
        allowed_radius: Optional[int] = _DEFAULT_ALLOWED_RADIUS,
        adjust_min_radius: Optional[int] = None,
        exclude_pinched_signals: bool = True,
        check_local_maxima: bool = True,
        strict: bool = True,
    ) -> list[Signal]:
        """Extract signals from a single 2D thresholded image.

        Args:
            image: 2D binary-thresholded grayscale image.
            min_contour_area: Discard contours smaller than this (pixels²).
            max_contour_area: Upper area limit (currently not enforced; kept for API parity).
            circularity_threshold: Minimum circularity metric.
            color: Visualization colour assigned to found signals.
            threshold: Pixel intensity threshold for binarisation.
            allowed_radius: Maximum allowed signal radius.
            adjust_min_radius: Expand radius to this value if below it.
            exclude_pinched_signals: Reject non-convex contours.
            check_local_maxima: Reject multi-maxima signals.
            strict: Only return signals that pass all filters.

        Returns:
            List of validated Signal objects.
        """
        _, binary = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
        raw_contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in raw_contours if cv2.contourArea(c) > min_contour_area]

        raw_signals = [
            self._measure_contour(c, self._avg_projection, adjust_min_radius=adjust_min_radius)
            for c in contours
        ]

        filtered = self._validate_signals(
            raw_signals,
            circularity_threshold=circularity_threshold,
            allowed_radius=allowed_radius,
            exclude_pinched_signals=exclude_pinched_signals,
            check_local_maxima=check_local_maxima,
            strict=strict,
        )

        if color is not None:
            for s in filtered:
                s.circle_color = color

        return filtered

    def _apply_signal_mask(
        self,
        image: np.ndarray,
        signals: list[Signal],
        threshold: int = 0,
        use_circle: bool = True,
    ) -> np.ndarray:
        """Zero out the areas covered by the detected signals in an image or stack.

        Args:
            image: 2D or 3D (Z, Y, X) image.
            signals: Signals whose footprint should be masked out.
            threshold: After masking, zero out pixels below this intensity.
            use_circle: Use circular footprints; otherwise use contour fill.

        Returns:
            Masked copy of the input.
        """
        masked = image.copy()
        is_2d = masked.ndim == 2
        if is_2d:
            masked = masked[np.newaxis]

        _d, height, width = masked.shape
        stamp = np.zeros((height, width), dtype=np.uint8)

        for s in signals:
            if use_circle and s.center is not None:
                x, y = s.center
                r = max(int((s.radius or 0) + 5), 5)
                ys, xs = np.ogrid[:height, :width]
                stamp |= ((xs - x) ** 2 + (ys - y) ** 2 <= r ** 2).astype(np.uint8)
            elif not use_circle and s.coordinates is not None:
                cv2.drawContours(stamp, [s.coordinates], -1, 255, thickness=cv2.FILLED)

        if use_circle:
            for z in range(masked.shape[0]):
                masked[z][stamp.astype(bool)] = 0
            masked = np.squeeze(masked)
            masked[masked < threshold] = 0
        else:
            masked = np.squeeze(masked)
            masked = cv2.bitwise_and(masked, stamp)

        return masked

    def _find_peak_signals(self, image: np.ndarray) -> list[Signal]:
        """Detect signals using local intensity peaks (skimage peak_local_max).

        Args:
            image: 2D grayscale image.

        Returns:
            List of Signal objects centred on detected peaks.
        """
        peaks = peak_local_max(image, min_distance=_MIN_PEAK_DISTANCE, threshold_abs=0, exclude_border=False)
        return [
            Signal(
                center=(int(x), int(y)),
                radius=_PEAK_RADIUS,
                center_inside=(int(y), int(x)),
                radius_inside=_PEAK_RADIUS,
                minor=_PEAK_RADIUS,
                area_contour=_PEAK_CIRCLE_AREA,
                area_circle=_PEAK_CIRCLE_AREA,
                area_ratio=1.0,
                perimeter=_PEAK_CIRCLE_PERIMETER,
                perimeter_ratio=1.0,
                orientation=None,
                coordinates=None,
                local_maxima=None,
                is_valid=True,
                circle_color=_PEAK_COLOR,
            )
            for y, x in peaks
        ]

    @staticmethod
    def _blur_iterative(image: np.ndarray, iterations: int = 1) -> np.ndarray:
        """Apply Gaussian blur repeatedly to an image.

        Args:
            image: Input grayscale image.
            iterations: Number of blur passes.

        Returns:
            Blurred image.
        """
        result = image.copy()
        for _ in range(iterations):
            result = cv2.GaussianBlur(result, _BLUR_KERNEL, 0)
        return result

    @staticmethod
    def _filter_by_radius(
        signals: list[Signal],
        max_radius: Optional[int] = None,
        min_radius: Optional[int] = None,
    ) -> list[Signal]:
        """Filter signals by radius and remove overlapping circles.

        When called with radius bounds, returns only signals within those bounds.
        Without bounds, removes duplicate centres and inner circles (non-solitary).

        Args:
            signals: Input signal list.
            max_radius: Discard signals with radius > max_radius.
            min_radius: Discard signals with radius <= min_radius.

        Returns:
            Filtered signal list.
        """
        if max_radius is not None or min_radius is not None:
            return [
                s for s in signals
                if (max_radius is None or (s.radius or 0) <= max_radius)
                and (min_radius is None or (s.radius or 0) > min_radius)
            ]

        seen_centers: set[tuple[int, int]] = set()
        unique: list[Signal] = []
        for s in signals:
            if s.center not in seen_centers:
                seen_centers.add(s.center)
                unique.append(s)

        unique.sort(key=lambda s: s.radius or 0, reverse=True)
        others = copy.deepcopy(unique)
        solitary: list[Signal] = []

        for sig in unique:
            others.pop(0)
            cx, cy = sig.center
            r = sig.radius or 0
            is_solitary = all(
                not (
                    math.sqrt((o.center[0] - cx) ** 2 + (o.center[1] - cy) ** 2) <= r
                    and sig.center != o.center
                )
                for o in others
            )
            if is_solitary:
                solitary.append(sig)

        return solitary

    def _threshold_intervals(self, image: np.ndarray) -> Generator[np.ndarray, None, None]:
        """Generate binary images for each thresholding interval.

        Args:
            image: 2D grayscale image.

        Yields:
            Binary image (uint8) for each (start, max) interval.
        """
        blurred = cv2.GaussianBlur(image, _BLUR_KERNEL, 0)
        for lo, hi in self._thresholding_intervals:
            binary = np.where((blurred > hi) | (blurred < lo), 0, 255).astype(np.uint8)
            _, thresholded = cv2.threshold(binary, 254, 255, cv2.THRESH_BINARY)
            yield thresholded

    def _detect_at_threshold(
        self,
        image: np.ndarray,
        min_contour_area: int = 4,
        circularity_threshold: Optional[float] = None,
        color: Optional[tuple[int, int, int]] = (255, 255, 255),
        threshold: int = 0,
        allowed_radius: Optional[int] = _DEFAULT_ALLOWED_RADIUS,
        adjust_min_radius: Optional[int] = None,
        exclude_pinched_signals: bool = True,
        check_local_maxima: bool = True,
        strict: bool = True,
        use_threshold_intervals: bool = False,
        use_peak_detection_only: bool = False,
    ) -> list[Signal]:
        """Run one detection pass across a 2D image or 3D stack.

        Iterates over each z-slice; applies interval thresholding, peak detection,
        or standard contour extraction depending on the flags.

        Args:
            image: 2D or 3D (Z, Y, X) image.
            (all other args): Forwarded to _extract_from_threshold or _find_peak_signals.

        Returns:
            Accumulated list of Signal objects.
        """
        if image.ndim == 2:
            image = image[np.newaxis]

        all_signals: list[Signal] = []

        for z in range(image.shape[0]):
            if use_peak_detection_only:
                all_signals.extend(self._find_peak_signals(image[z]))
            elif use_threshold_intervals:
                for binary in self._threshold_intervals(image[z]):
                    all_signals.extend(self._extract_from_threshold(binary, min_contour_area=min_contour_area))
            else:
                all_signals.extend(
                    self._extract_from_threshold(
                        image[z],
                        min_contour_area=min_contour_area,
                        circularity_threshold=circularity_threshold,
                        color=color,
                        threshold=threshold,
                        allowed_radius=allowed_radius,
                        adjust_min_radius=adjust_min_radius,
                        exclude_pinched_signals=exclude_pinched_signals,
                        check_local_maxima=check_local_maxima,
                        strict=strict,
                    )
                )

        return all_signals

    @staticmethod
    def _assign_z_coordinate(
        signals: list[Signal],
        stack: np.ndarray,
        radius: int = _Z_ASSIGN_RADIUS,
    ) -> list[Signal]:
        """Assign the z-index with peak circular intensity to each signal.

        For each signal, sums pixel intensities within a circular region of
        the given radius across all z-slices and assigns the brightest slice
        as the signal's z coordinate.

        Args:
            signals: Signals to annotate (modified in-place).
            stack: 3D z-stack (Z, Y, X).
            radius: Radius of the circular search region.

        Returns:
            The same list with .z populated on each Signal.
        """
        z_size, y_size, x_size = stack.shape
        diameter = 2 * radius + 1
        gy, gx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
        circular = (gx ** 2 + gy ** 2) <= radius ** 2
        mask_shape = circular.shape

        for s in signals:
            if s.center is None:
                continue
            xc, yc = s.center
            best_z, best_sum = 0, float('-inf')
            for z in range(z_size):
                x_min, x_max = max(0, xc - radius), min(x_size, xc + radius + 1)
                y_min, y_max = max(0, yc - radius), min(y_size, yc + radius + 1)
                roi = stack[z, y_min:y_max, x_min:x_max]
                adj_mask = circular[:roi.shape[0], :roi.shape[1]]
                intensity = float(np.sum(np.where(adj_mask, roi, 0)))
                if intensity > best_sum:
                    best_sum = intensity
                    best_z = z
            s.z = best_z

        return signals

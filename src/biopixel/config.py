"""Central configuration: constants, DetectionConfig, and ModelRegistry.

All magic numbers that appeared across the codebase are consolidated here as
typed Final constants. Detector configuration is a frozen dataclass with
lazy CUDA detection to avoid import-time side effects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Final

import platformdirs
import torch

# ---------------------------------------------------------------------------
# Physical / algorithmic constants
# ---------------------------------------------------------------------------

RESOLUTION_XY: Final[float] = 5.0
"""Default XY pixel size in µm/pixel."""

RESOLUTION_Z: Final[float] = 1.0
"""Default Z step size in µm/slice."""

PODOSOME_SIZE_UM: Final[float] = 1.0
"""Default podosome size parameter for dilation kernels (µm)."""

PLA_RESOLUTION_FACTOR: Final[float] = 17.0
"""Pixel-to-µm conversion factor used in PLA distance calculations."""

RADIAL_DIRECTIONS: Final[int] = 360
"""Number of angular directions sampled per radial profile extraction."""

RADIAL_SAMPLES: Final[int] = 100
"""Number of radial distance samples per direction."""

RADIAL_INTERPOLATION_Z: Final[int] = 100
"""Target Z resolution after interpolation of radial profiles."""

DEFAULT_COLORMAPS: Final[tuple[str, ...]] = (
    'afmhot', 'mako', 'viridis', 'plasma', 'inferno', 'cividis',
)
"""Colormaps cycled when rendering multiple channel profiles."""

MICROSCOPY_EXTENSIONS: Final[frozenset[str]] = frozenset({
    '.lif', '.czi', '.nd', '.oib', '.tif', '.tiff',
})
"""Supported microscopy file extensions for experiment discovery."""

CONTROL_KEYWORDS: Final[frozenset[str]] = frozenset({
    'control', 'ctrl', 'test_control', 'negative', 'baseline', 'untreated',
})
"""Filename substrings that identify a file as a control condition."""


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

def _resolve_model_base() -> Path:
    """Locate the model directory: user data dir first, then project root fallback."""
    user_path = Path(platformdirs.user_data_dir('biopixel')) / 'models'
    if user_path.exists():
        return user_path
    # Resolves from src/biopixel/config.py → src/biopixel → src → <project_root>
    return Path(__file__).parent.parent.parent / 'models'


@dataclass(frozen=True)
class ModelRegistry:
    """Registry of trained Cellpose model paths.

    Checks the user data directory first (for installed models), then falls back
    to the project-local ``models/`` directory for development use.

    Attributes:
        base_path: Root directory containing all model files.
    """

    base_path: Path = field(default_factory=_resolve_model_base)

    @property
    def user_path(self) -> Path:
        """Platform user data directory for model storage."""
        return Path(platformdirs.user_data_dir('biopixel')) / 'models'

    @property
    def macrophage(self) -> Path:
        """Path to the macrophage cell segmentation model (macropose2)."""
        return self.base_path / 'macropose2'

    @property
    def podosomes(self) -> Path:
        """Path to the podosome segmentation model (podotect)."""
        return self.base_path / 'podotect'

    def resolve(self, name: str) -> Path:
        """Return the path for a named model.

        Args:
            name: One of 'macrophage' or 'podosomes'.

        Returns:
            Absolute path to the model file.

        Raises:
            KeyError: If the name is not a recognised model.
        """
        mapping = {'macrophage': self.macrophage, 'podosomes': self.podosomes}
        if name not in mapping:
            raise KeyError(f"Unknown model '{name}'. Available: {list(mapping)}")
        return mapping[name]


# ---------------------------------------------------------------------------
# Detection configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DetectionConfig:
    """Frozen configuration for Cellpose-based segmentation.

    Construct once and pass to any segmentor via dependency injection.
    CUDA availability is checked lazily the first time ``device`` is accessed,
    producing no import-time side effects.

    Attributes:
        model: Model name ('macrophage' or 'podosomes') or absolute path string.
        detection_channel: Primary channel index used for segmentation.
        auxiliary_channel: Secondary channel (nuclear / cytoplasm channel for Cellpose).
        diameter: Expected object diameter in pixels; 0 = auto-estimate.
        flow_threshold: Cellpose flow error threshold (higher = more permissive).
        cellprob_threshold: Cellpose cell probability threshold.
        min_size: Minimum object size in pixels² to retain after segmentation.
        do_3d: If True, run Cellpose in full 3D mode rather than per-slice.
    """

    model: str = 'macrophage'
    detection_channel: int = 1
    auxiliary_channel: int = 0
    diameter: int = 10
    flow_threshold: float = 0.9
    cellprob_threshold: float = 0.0
    min_size: int = 15
    do_3d: bool = False

    @cached_property
    def device(self) -> str:
        """'cuda' if a CUDA-capable GPU is available, else 'cpu'."""
        return 'cuda' if torch.cuda.is_available() else 'cpu'

    @cached_property
    def model_path(self) -> Path:
        """Resolved absolute path to the Cellpose model file.

        If ``model`` is an existing path string, it is returned directly.
        Otherwise resolved from :class:`ModelRegistry`.
        """
        candidate = Path(self.model)
        if candidate.exists():
            return candidate
        return ModelRegistry().resolve(self.model)

    @property
    def use_gpu(self) -> bool:
        """True when a CUDA GPU is available for inference."""
        return self.device == 'cuda'

"""BioPixel — automated 3D microscopy image analysis for macrophage podosome research.

Two primary analysis workflows:
  - PLA spatial mapping: detect and spatially map protein-protein interaction signals.
  - 3D radial profiling: extract radial intensity profiles around podosome centroids.

Quickstart:
    >>> from biopixel import pla_analysis_run, PerFolderDiscovery
    >>> pla_analysis_run('/path/to/experiment')
"""

from importlib.metadata import version

from imagetensors import ImageReader

from biopixel.pipeline.discovery import AutoDiscovery, PatternDiscovery, PerFileDiscovery, PerFolderDiscovery
from biopixel.pipeline.experiment import ChannelPlan
from biopixel.pipeline.pla import pla_analysis_run
from biopixel.pipeline.profiling import podosome_profile_run
from biopixel.visualization.pla import PlaVisualizer
from biopixel.visualization.profiles import ProfileVisualizer

__version__ = version('biopixel')

__all__ = [
    '__version__',
    'ImageReader',
    'AutoDiscovery',
    'ChannelPlan',
    'PatternDiscovery',
    'PerFileDiscovery',
    'PerFolderDiscovery',
    'PlaVisualizer',
    'ProfileVisualizer',
    'pla_analysis_run',
    'podosome_profile_run',
]

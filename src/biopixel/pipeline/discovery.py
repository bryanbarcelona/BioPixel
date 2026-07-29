"""Experiment discovery strategies — Strategy Pattern for file grouping.

Replaces the hard-coded two-mode switching in ExperimentHandler with a proper
Protocol + three built-in implementations that can be injected into ProfilingPipeline.

Usage:
    >>> from biopixel.pipeline.discovery import PerFolderDiscovery
    >>> from biopixel.pipeline.experiment import ChannelPlan
    >>> plan = ChannelPlan({0: 'F-Actin', 1: 'Drebrin'})
    >>> for experiment in PerFolderDiscovery().discover(root, plan):
    ...     run_analysis(experiment)
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, runtime_checkable

from biopixel.config import MICROSCOPY_EXTENSIONS
from biopixel.pipeline.experiment import ChannelPlan, Experiment


@runtime_checkable
class ExperimentDiscovery(Protocol):
    """Protocol for experiment discovery strategies.

    Any class implementing this method can be passed as the ``discovery``
    argument to ProfilingPipeline or podosome_profile_run.
    """

    def discover(self, root: Path, channel_plan: ChannelPlan) -> Iterator[Experiment]:
        """Partition image files under root into Experiment objects.

        Args:
            root: Directory to search for microscopy images.
            channel_plan: Declares how channel indices map to display names.

        Yields:
            Experiment objects, one per discovered group.
        """
        ...


def _collect_microscopy_files(directory: Path) -> list[Path]:
    """Return all microscopy image files in a directory (non-recursive).

    Args:
        directory: Directory to search.

    Returns:
        Sorted list of matching file paths.
    """
    files: list[Path] = []
    nd_stems = {f.stem for f in directory.iterdir() if f.is_file() and f.suffix.lower() == '.nd'}

    for f in sorted(directory.iterdir()):
        if not f.is_file():
            continue
        ext = f.suffix.lower()
        if ext in MICROSCOPY_EXTENSIONS - {'.tif', '.tiff'}:
            files.append(f)
        elif ext in {'.tif', '.tiff'}:
            # Skip TIF stacks that belong to a Nikon ND acquisition
            if not any(f.name.startswith(stem) for stem in nd_stems):
                files.append(f)

    return files


class PerFileDiscovery:
    """One experiment per microscopy file.

    Suitable when each acquisition file represents an independent biological
    condition or replicate.
    """

    def discover(self, root: Path, channel_plan: ChannelPlan) -> Iterator[Experiment]:
        """Yield one Experiment per microscopy file found directly under root.

        Args:
            root: Root directory to scan.
            channel_plan: Channel index → name mapping.

        Yields:
            Experiment objects.
        """
        for f in _collect_microscopy_files(root):
            channels = channel_plan.resolve(stem=f.stem, base_dir=root)
            yield Experiment(
                label=f.stem,
                files=(f,),
                channels=channels,
                cache_path=root / f'{f.stem}.bppfx',
            )


class PerFolderDiscovery:
    """One experiment per subdirectory (plus root if it contains files directly).

    Suitable when each folder represents one biological condition or donor,
    containing multiple acquisition files from the same experiment.
    """

    def discover(self, root: Path, channel_plan: ChannelPlan) -> Iterator[Experiment]:
        """Yield one Experiment per folder that contains microscopy files.

        Also includes root itself if it directly contains image files.

        Args:
            root: Root directory to scan recursively.
            channel_plan: Channel index → name mapping.

        Yields:
            Experiment objects.
        """
        dirs_to_check: list[Path] = [root] + sorted(
            p for p in root.rglob('*') if p.is_dir()
        )

        for folder in dirs_to_check:
            files = _collect_microscopy_files(folder)
            if not files:
                continue

            label = folder.name
            channels = channel_plan.resolve(stem=label, base_dir=root)

            yield Experiment(
                label=label,
                files=tuple(files),
                channels=channels,
                cache_path=root / f'{label}.bppfx',
            )


class PatternDiscovery:
    """Group files by a regex pattern applied to the filename stem.

    Files whose stems match the pattern are grouped by the first capturing
    group. Files that do not match are skipped.

    Example:
        >>> # Group files like 'donor1_ctrl.lif', 'donor1_treat.lif' by donor prefix
        >>> strategy = PatternDiscovery(pattern=r'^(donor\\d+)_')
    """

    def __init__(self, pattern: str) -> None:
        """Initialise with a compiled regex pattern.

        Args:
            pattern: Regular expression with exactly one capturing group that
                yields the experiment label from the filename stem.
        """
        self._pattern = re.compile(pattern)

    def discover(self, root: Path, channel_plan: ChannelPlan) -> Iterator[Experiment]:
        """Yield one Experiment per group of files matching the pattern.

        Args:
            root: Directory to scan.
            channel_plan: Channel index → name mapping.

        Yields:
            Experiment objects grouped by the first regex capture group.
        """
        groups: dict[str, list[Path]] = defaultdict(list)

        for f in _collect_microscopy_files(root):
            m = self._pattern.search(f.stem)
            if m:
                groups[m.group(1)].append(f)

        for label, files in sorted(groups.items()):
            channels = channel_plan.resolve(stem=label, base_dir=root)
            yield Experiment(
                label=label,
                files=tuple(sorted(files)),
                channels=channels,
                cache_path=root / f'{label}.bppfx',
            )


# ---------------------------------------------------------------------------
# Format-aware automatic discovery
# ---------------------------------------------------------------------------

# Multi-series formats: one file contains multiple independent scenes.
# One file = one experiment.
_MULTI_SERIES_EXTENSIONS: frozenset[str] = frozenset({'.lif', '.nd', '.czi'})

# Single-scene formats: each file is one scene.
# A folder of these files = one experiment.
_SINGLE_SCENE_EXTENSIONS: frozenset[str] = frozenset({'.oib', '.tif', '.tiff'})


class AutoDiscovery:
    """Format-aware discovery that selects the correct strategy automatically.

    Inspects the microscopy files present in the root directory and routes to:

    - :class:`PerFileDiscovery` when multi-series formats are found (LIF, ND, CZI).
      Each file contains multiple scenes from the same experiment and is therefore
      treated as one independent experiment unit.

    - :class:`PerFolderDiscovery` when only single-scene formats are found (OIB, TIF).
      In these layouts a folder of single-image files belongs to one experiment.

    This matches the most common real-world lab setups without requiring the user
    to specify a strategy explicitly.
    """

    def discover(self, root: Path, channel_plan: ChannelPlan) -> Iterator[Experiment]:
        """Auto-detect the appropriate strategy and yield experiments.

        Args:
            root: Root directory of the experiment data.
            channel_plan: Channel index → name mapping.

        Yields:
            Experiment objects using the inferred grouping strategy.
        """
        files = _collect_microscopy_files(root)
        if not files:
            return

        extensions = {f.suffix.lower() for f in files}
        if extensions & _MULTI_SERIES_EXTENSIONS:
            # LIF / ND / CZI present → each file is its own experiment
            yield from PerFileDiscovery().discover(root, channel_plan)
        else:
            # OIB / TIF only → group files within each folder
            yield from PerFolderDiscovery().discover(root, channel_plan)

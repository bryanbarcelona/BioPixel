"""Typed experiment configuration dataclasses.

Replaces the untyped dict passed between ExperimentHandler and
PodosomeExperimentRunner. All experiment metadata is now strongly typed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ChannelConfig:
    """Metadata for one imaging channel within an experiment.

    Attributes:
        name: Display name for this channel (e.g. 'F-Actin', 'Drebrin $\\Delta$ADF').
        plot_path: Absolute path where the rendered profile plot will be saved.
    """

    name: str
    plot_path: Path


@dataclass(frozen=True)
class Experiment:
    """One discrete biological experiment — a collection of image files with channel metadata.

    Attributes:
        label: Human-readable experiment name (typically derived from directory or filename).
        files: Ordered tuple of microscopy image file paths belonging to this experiment.
        channels: Mapping from zero-based channel index to channel configuration.
        cache_path: Path where the serialised result will be written for fast re-runs.
    """

    label: str
    files: tuple[Path, ...]
    channels: dict[int, ChannelConfig]
    cache_path: Path


@dataclass(frozen=True)
class ChannelPlan:
    """Declares how channel indices map to names for a set of experiments.

    Attributes:
        mapping: Mapping from zero-based channel index to display name.

    Example:
        >>> plan = ChannelPlan({0: 'F-Actin', 1: 'Drebrin'})
        >>> plan.mapping[0]
        'F-Actin'
    """

    mapping: dict[int, str]

    @classmethod
    def from_filename_stem(
        cls,
        stem_index: int,
        others: dict[int, str] | None = None,
    ) -> ChannelPlan:
        """Create a plan where one channel name is derived from the image filename stem.

        The entry at stem_index is stored as the sentinel string 'from_filename';
        ExperimentLayout replaces it with the actual filename stem at discovery time.

        Args:
            stem_index: Channel index whose name comes from the image filename.
            others: Fixed names for all other channels.

        Returns:
            ChannelPlan with a 'from_filename' sentinel at stem_index.

        Example:
            >>> plan = ChannelPlan.from_filename_stem(stem_index=1, others={0: 'F-Actin'})
        """
        mapping = dict(others or {})
        mapping[stem_index] = 'from_filename'
        return cls(mapping=mapping)

    @staticmethod
    def _clean_name(name: str) -> str:
        """Apply display-name transformations (e.g. 'delta' → r'$\\Delta$')."""
        if 'delta' in name.lower():
            name = name.replace('delta', r'$\Delta$')
        return name

    def resolve(self, stem: str, base_dir: Path) -> dict[int, ChannelConfig]:
        """Resolve the plan against a concrete filename stem and output directory.

        Replaces any 'from_filename' sentinel with the given stem.

        Args:
            stem: Filename stem of the primary image file.
            base_dir: Directory where plot files will be saved.

        Returns:
            Dict mapping channel index → ChannelConfig.
        """
        resolved: dict[int, ChannelConfig] = {}
        for idx, name in self.mapping.items():
            raw = stem if name == 'from_filename' else name
            display = self._clean_name(raw)
            # Use the raw name (no LaTeX markup) in the filename to avoid
            # backslashes in r'$\Delta$' being interpreted as path separators.
            resolved[idx] = ChannelConfig(
                name=display,
                plot_path=base_dir / f'{stem}_{raw}.png',
            )
        return resolved

"""ProfilingPipeline — end-to-end podosome radial profiling with experiment discovery.

Replaces the rigid PodosomeExperimentRunner + ExperimentHandler pair with a proper
Strategy-pattern pipeline that accepts any ExperimentDiscovery implementation.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np

from biopixel.analysis.radial_profiles import RadialProfiler
from biopixel.config import DEFAULT_COLORMAPS
from biopixel.detection.macrophage import MacrophageSegmentor
from biopixel.detection.podosome._assembler import Podosome3DAssembler
from biopixel.detection.podosome._segmentor import PodosomeSegmentor
from biopixel.models.results import PodosomeProfileResult
from biopixel.pipeline.discovery import AutoDiscovery, ExperimentDiscovery
from biopixel.pipeline.experiment import ChannelPlan, Experiment
from imagetensors import ImageReader


class ProfilingPipeline:
    """Orchestrate podosome radial profiling across a set of experiments.

    Uses a pluggable ExperimentDiscovery strategy to partition image files into
    experiments, then processes each experiment's files and caches results.

    Attributes:
        root: Root directory containing image files.
        channel_plan: Channel index to name mapping.
        discovery: Strategy for partitioning files into experiments.
    """

    def __init__(
        self,
        root: str | Path,
        channel_plan: ChannelPlan,
        discovery: ExperimentDiscovery | None = None,
    ) -> None:
        """Initialise the pipeline.

        Args:
            root: Root directory of the experiment data.
            channel_plan: Declares which channels to profile and their names.
            discovery: Experiment discovery strategy. Defaults to PerFolderDiscovery.
        """
        self.root = Path(root).expanduser().resolve()
        self.channel_plan = channel_plan
        self.discovery = discovery or AutoDiscovery()

    def run(self) -> dict[str, dict[int, PodosomeProfileResult]]:
        """Process all discovered experiments and return profile results.

        Returns:
            Nested dict: {experiment_label: {channel_index: PodosomeProfileResult}}.
        """
        all_results: dict[str, dict[int, PodosomeProfileResult]] = {}

        for experiment in self.discovery.discover(self.root, self.channel_plan):
            results = self._run_experiment(experiment)
            all_results[experiment.label] = results

        return all_results

    # ------------------------------------------------------------------
    # Private per-experiment processing
    # ------------------------------------------------------------------

    def _run_experiment(self, experiment: Experiment) -> dict[int, PodosomeProfileResult]:
        """Run or load a single experiment.

        Args:
            experiment: Typed experiment descriptor.

        Returns:
            Dict mapping channel index to PodosomeProfileResult.
        """
        if experiment.cache_path.exists():
            return _load_cache(experiment.cache_path)

        results: dict[int, PodosomeProfileResult] = {
            idx: PodosomeProfileResult(
                file_path=cfg.plot_path,
                profile_name=cfg.name,
            )
            for idx, cfg in experiment.channels.items()
        }

        from biopixel.visualization.podosome_overlay import PodosomeOverlayRenderer

        overlay_dir = experiment.cache_path.parent / 'overlays'

        for file_idx, file_path in enumerate(experiment.files, start=1):
            print(f'  Processing: {file_path.name}')
            for scene_idx, img in enumerate(ImageReader(str(file_path)), start=1):
                scene = img.array
                for cell_idx, cell in enumerate(
                    MacrophageSegmentor(scene, channel=0, only_center_mask=False).blackout_non_mask_areas(),
                    start=1,
                ):
                    podosome_mask = PodosomeSegmentor(cell, channel=0).segment()
                    assembler = Podosome3DAssembler(mask_3d=podosome_mask)
                    cell_result = assembler.assemble()

                    stem = overlay_dir / f'podosome_f{file_idx:02d}_s{scene_idx:02d}_c{cell_idx:02d}'
                    PodosomeOverlayRenderer.render_cell(cell, cell_result, stem)

                    for channel_idx in results:
                        profiler = RadialProfiler(
                            image_data=cell,
                            podosome_cell=cell_result,
                            channel_index=channel_idx,
                        )
                        profile, sample_count = profiler.analyze()
                        results[channel_idx].update_from_cell(
                            podosome_count=profiler.podosome_count,
                            radial_count=sample_count,
                            profiles=profile,
                        )

        _save_cache(results, experiment.cache_path)
        return results


def _save_cache(results: dict, path: Path) -> None:
    with path.open('wb') as fh:
        pickle.dump(results, fh)


def _load_cache(path: Path) -> dict:
    with path.open('rb') as fh:
        return pickle.load(fh)  # noqa: S301


def podosome_profile_run(
    experiment_path: str,
    output_path: Optional[str] = None,
    channel_plan: Optional[ChannelPlan] = None,
    discovery: Optional[ExperimentDiscovery] = None,
) -> dict[str, dict[int, PodosomeProfileResult]]:
    """Convenience wrapper — run podosome profiling and render all profile plots.

    Default channel plan: channel 0 = 'F-Actin' (podosome marker, used for
    segmentation), channel 1 = name derived from the image filename (the protein
    being profiled). Both channels are profiled and plotted.

    Default discovery: AutoDiscovery — infers PerFileDiscovery for LIF/ND/CZI
    (multi-series formats where one file = one experiment) or PerFolderDiscovery
    for OIB/TIF (single-scene formats where a folder = one experiment).

    Args:
        experiment_path: Root directory of the experiment data.
        output_path: Not currently used; kept for API symmetry with pla_analysis_run.
        channel_plan: Override the default two-channel plan.
        discovery: Override the automatic discovery strategy.

    Returns:
        Nested dict: {experiment_label: {channel_index: PodosomeProfileResult}}.
    """
    from biopixel.visualization.profiles import ProfileVisualizer

    # Match original ExperimentHandler behaviour:
    # channel 0 = F-Actin (structural), channel 1 = protein-of-interest (from filename)
    plan = channel_plan or ChannelPlan.from_filename_stem(
        stem_index=1, others={0: 'F-Actin'}
    )
    pipeline = ProfilingPipeline(experiment_path, channel_plan=plan, discovery=discovery)
    all_results = pipeline.run()

    colormaps = list(DEFAULT_COLORMAPS)

    for _label, channel_results in all_results.items():
        for cmap_idx, (channel_idx, result) in enumerate(channel_results.items()):
            cmap = colormaps[cmap_idx % len(colormaps)]
            ProfileVisualizer(result, cmap=cmap).render(save_path=result.file_path)

    return all_results

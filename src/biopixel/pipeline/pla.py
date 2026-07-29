"""PlaPipeline — end-to-end PLA experiment orchestration with caching.

Processes all image files in an experiment directory, detecting macrophage cells,
PLA signals, and podosome associations, then aggregates results into a
PLAExperimentResult. Results are cached as .bpx files to avoid re-computation.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Optional

import numpy as np

from biopixel._internal.image_tools import normalize_to_uint8
from biopixel.analysis.pla import PlaSignalMapper
from biopixel.config import CONTROL_KEYWORDS, MICROSCOPY_EXTENSIONS, DetectionConfig
from biopixel.detection.macrophage import MacrophageSegmentor
from biopixel.models.results import CellSnapshot, PLACellResult, PLAExperimentResult
from biopixel.models.signal import Signal
from imagetensors import ImageReader

# Type alias for the control-detection predicate
ControlPredicate = Callable[[Path], bool]


def keyword_control_predicate(path: Path) -> bool:
    """Return True if the filename stem contains any standard control keyword.

    Args:
        path: Path to the image file.

    Returns:
        True when the filename indicates a control condition.
    """
    stem = path.stem.lower()
    return any(kw in stem for kw in CONTROL_KEYWORDS)


class PlaPipeline:
    """Orchestrate PLA analysis across all image files in an experiment directory.

    Iterates over files, extracts per-cell images via MacrophageSegmentor, runs
    PlaSignalMapper on each cell, and collects results into PLAExperimentResult.
    Results are persisted to a .bpx cache file to allow fast re-runs.

    Attributes:
        image_paths: Resolved list of image file paths to process.
        base_directory: Root directory of the experiment.
    """

    _SUPPORTED_EXTENSIONS: frozenset[str] = MICROSCOPY_EXTENSIONS

    def __init__(
        self,
        image_path: str | Path,
        control_predicate: ControlPredicate = keyword_control_predicate,
        detection_config: Optional[DetectionConfig] = None,
    ) -> None:
        """Initialise the pipeline.

        Args:
            image_path: Path to a single image file or a directory of image files.
            control_predicate: Callable that returns True for control-condition files.
            detection_config: Optional DetectionConfig override for podosome segmentation.

        Raises:
            FileNotFoundError: If the path does not exist.
        """
        path_obj = Path(image_path).expanduser().resolve()
        if not path_obj.exists():
            raise FileNotFoundError(f"Path '{image_path}' does not exist.")

        self.base_directory: Path = path_obj.parent if path_obj.is_file() else path_obj
        self.image_paths: list[Path] = self._resolve_paths(path_obj)
        self._control_predicate = control_predicate
        self._detection_config = detection_config

        self._file_idx: int = 0
        self._scene_idx: int = 0
        self._cell_idx: int = 0
        self._donor_count: int = 0
        self._cell_count: int = 0
        self.experiment_result: Optional[PLAExperimentResult] = None

    def run(self, use_cache: bool = True, force_recompute: bool = False) -> PLAExperimentResult:
        """Execute the PLA experiment, using cache when available.

        Args:
            use_cache: Load from cache if a .bpx file exists. Defaults to True.
            force_recompute: Ignore existing cache and recompute. Defaults to False.

        Returns:
            Populated PLAExperimentResult.
        """
        cache = self._cache_path()
        if use_cache and cache.exists() and not force_recompute:
            self.experiment_result = _load_cache(cache)
            return self.experiment_result

        self.experiment_result = PLAExperimentResult()
        self._donor_count += 1
        self._process_files()
        _save_cache(self.experiment_result, cache)
        return self.experiment_result

    # ------------------------------------------------------------------
    # Private orchestration
    # ------------------------------------------------------------------

    def _resolve_paths(self, root: Path) -> list[Path]:
        if root.is_file():
            return [root]
        return sorted(
            f for f in root.glob('*')
            if f.is_file() and f.suffix.lower() in self._SUPPORTED_EXTENSIONS
        )

    def _process_files(self) -> None:
        for idx, path in enumerate(self.image_paths, start=1):
            self._file_idx = idx
            self._scene_idx = 0
            self._cell_idx = 0
            is_control = self._control_predicate(path)
            self._process_scenes(path, is_control)

    def _process_scenes(self, file_path: Path, is_control: bool) -> None:
        for scene_idx, img in enumerate(ImageReader(str(file_path)), start=1):
            self._scene_idx = scene_idx
            self._cell_idx = 0
            self._process_cells(img.array, file_path, is_control)

    def _process_cells(self, scene: np.ndarray, file_path: Path, is_control: bool) -> None:
        for cell_idx, cell in enumerate(
            MacrophageSegmentor(scene, channel=-1, only_center_mask=False).blackout_non_mask_areas(),
            start=1,
        ):
            self._cell_idx = cell_idx
            self._cell_count += 1

            mapper = PlaSignalMapper(
                image_data=cell,
                control=is_control,
                podosome_channel=-1,
                signal_channel=0,
            )
            signals = mapper.analyze()
            snapshot = _build_snapshot(cell, mapper)

            subdir = (
                self.base_directory / 'overlays' / ('control' if is_control else 'treatment')
            )
            stem = _cell_overlay_stem(self._file_idx, self._scene_idx, cell_idx)
            _write_cell_tif(cell, signals, mapper.podosomes, subdir / f'{stem}.tif')

            result = PLACellResult(
                file_idx=self._file_idx,
                scene_idx=self._scene_idx,
                cell_idx=cell_idx,
                donor_id=self._donor_count,
                is_control=is_control,
                signals=signals,
                file_path=file_path,
                snapshot=snapshot,
            )
            self.experiment_result.update(result)  # type: ignore[union-attr]

    def _cache_path(self) -> Path:
        return self.base_directory / f'{self.base_directory.name}.bpx'


def _cell_overlay_stem(file_idx: int, scene_idx: int, cell_idx: int) -> str:
    return f'cell_f{file_idx:02d}_s{scene_idx:02d}_c{cell_idx:02d}'


def _build_snapshot(cell_image: np.ndarray, mapper: PlaSignalMapper) -> CellSnapshot:
    """Capture a compact display snapshot from an in-memory cell image and its mapper.

    Extracts the structure channel, max-projects across time and Z to produce a
    uint8 grayscale background, collapses the dilated podosome mask to 2D, and
    copies the per-podosome geometry dict from the mapper.
    """
    ndim = cell_image.ndim
    if ndim == 5:
        structure = cell_image[:, :, -1, :, :].max(axis=0)  # (Z, H, W)
    else:
        structure = cell_image[:, -1, :, :]  # (Z, H, W) for 4D input

    background = normalize_to_uint8(structure.max(axis=0).astype(np.float64))

    dilated = mapper.dilated_mask
    podosome_mask = dilated.max(axis=0) > 0

    return CellSnapshot(
        background_image=background,
        podosome_mask=podosome_mask,
        podosomes=mapper.podosomes,
    )


def _write_cell_tif(
    cell_image: np.ndarray,
    signals: list[Signal],
    podosomes: dict,
    output_path: Path,
) -> None:
    """Delegate 3D TIF overlay writing to the visualization layer."""
    from biopixel.visualization.pla_overlay import write_cell_overlay_tif

    write_cell_overlay_tif(cell_image, signals, podosomes, output_path)


def _save_cache(result: PLAExperimentResult, path: Path) -> None:
    with path.open('wb') as fh:
        pickle.dump(result, fh)


def _load_cache(path: Path) -> PLAExperimentResult:
    with path.open('rb') as fh:
        return pickle.load(fh)  # noqa: S301


def pla_analysis_run(
    experiment_path: str,
    output_path: Optional[str] = None,
    control_predicate: ControlPredicate = keyword_control_predicate,
) -> PLAExperimentResult:
    """Convenience wrapper — run PLA analysis and render the result plot.

    Args:
        experiment_path: Path to the experiment directory or a single image file.
        output_path: Optional output directory for plots. Defaults to experiment_path.
        control_predicate: File-level predicate for control condition detection.

    Returns:
        Populated PLAExperimentResult.
    """
    from biopixel.visualization.pla import PlaVisualizer
    from biopixel.visualization.pla_overlay import PlaOverlayRenderer

    in_path = Path(experiment_path).expanduser().resolve()
    out_path = Path(output_path).expanduser().resolve() if output_path else in_path
    out_path.mkdir(parents=True, exist_ok=True)

    pipeline = PlaPipeline(in_path, control_predicate=control_predicate)
    pipeline.run()
    result = pipeline.experiment_result

    visualizer = PlaVisualizer(result)
    visualizer.render(save_path=out_path / 'pla_signals.png', is_control=False)
    visualizer.render(save_path=out_path / 'pla_signals_control.png', is_control=True)

    PlaOverlayRenderer(result, out_path / 'overlays').render_all()

    print('\n--- Experiment Summary ---')
    print(f'Total Cells Processed: {result.total_cells}')
    print(f'Total Control Cells: {len(result.control_cells)}')
    print(f'Total Treatment Cells: {len(result.treatment_cells)}')
    print(f'Total Signals Detected: {result.total_signal_count}')
    print(f'Podosome-Associated Signals: {result.podosome_associated_count}')
    print(f'Non-Podosome Signals: {result.total_signal_count - result.podosome_associated_count}')
    print('\n--- Signal Counts by Group ---')
    print(f'Control   — Total: {result.count_signals(is_control=True)}')
    print(f'Control   — Podosome: {result.count_signals(is_control=True, podosome_associated=True)}')
    print(f'Control   — Non-podosome: {result.count_signals(is_control=True, podosome_associated=False)}')
    print(f'Treatment — Total: {result.count_signals(is_control=False)}')
    print(f'Treatment — Podosome: {result.count_signals(is_control=False, podosome_associated=True)}')
    print(f'Treatment — Non-podosome: {result.count_signals(is_control=False, podosome_associated=False)}')

    return result  # type: ignore[return-value]

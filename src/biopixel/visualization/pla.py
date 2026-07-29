"""PlaVisualizer — KDE joint plot of PLA signal spatial distribution vs podosome geometry."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from biopixel.config import PLA_RESOLUTION_FACTOR
from biopixel.models.results import PLAExperimentResult

_SPINE_COLOR: str = '#104862'
_HIST_ALPHA: float = 0.6
_STD_LINE_COLOR: str = 'black'
_STD_LINE_STYLE: str = 'dashed'
_STD_LINE_WIDTH: float = 1.2
_MEDIAN_LINE_COLOR: str = 'red'
_MEDIAN_LINE_WIDTH: float = 1.5
_PODO_APEX_Y: float = 1.0
_PODO_APEX_LABEL: str = 'Podosome Apex'
_PODO_APEX_COLOR: str = 'dimgray'
_FIGURE_TITLE_TREATMENT: str = 'PLA Signals — Treatment Condition'
_FIGURE_TITLE_CONTROL: str = 'PLA Signals — Control Condition'

_KIND_PARAMS: dict[str, dict] = {
    'hexbin': {'kind': 'hex', 'cmap': 'Blues', 'height': 8},
    'kde': {'kind': 'kde', 'fill': True, 'cmap': 'Blues', 'height': 8},
    'kde_smooth': {'kind': 'kde', 'fill': True, 'cmap': 'Blues', 'levels': 100, 'height': 8},
}


class PlaVisualizer:
    """Render the KDE joint distribution plot of PLA signal spatial metrics.

    Extracts distance-to-podosome and relative signal height from podosome-associated
    signals in a PLAExperimentResult, then renders a seaborn jointplot with
    marginal histograms, standard deviation markers, and a podosome apex reference line.

    Attributes:
        result: Experiment result to visualise.
        resolution_factor: Pixel-to-µm conversion for distance values.
    """

    def __init__(
        self,
        result: PLAExperimentResult,
        resolution_factor: float = PLA_RESOLUTION_FACTOR,
    ) -> None:
        """Initialise the visualizer.

        Args:
            result: Experiment result containing signal data.
            resolution_factor: Pixel-to-µm divisor applied to distance values.
        """
        self._result = result
        self._resolution_factor = resolution_factor

    def render(
        self,
        kind: Literal['hexbin', 'kde', 'kde_smooth'] = 'kde_smooth',
        save_path: Optional[Path | str] = None,
        show: bool = False,
        is_control: bool = False,
    ) -> None:
        """Render and optionally save the joint distribution plot.

        Args:
            kind: Plot type — 'hexbin', 'kde', or 'kde_smooth'.
            save_path: If provided, save the figure to this path at 300 DPI.
            show: If True, display the figure interactively.
            is_control: If True, plot control-condition signals; otherwise treatment.
        """
        signals = self._result.get_signals(podosome_associated=True, is_control=is_control)
        if not signals:
            print('PlaVisualizer: No podosome-associated signals to plot.')
            return

        distances = np.array([s.distance_to_podosome for s in signals]) / self._resolution_factor
        heights = np.array([s.relative_signal_height for s in signals])

        df = pd.DataFrame({'DistToPodo': distances, 'RelativeSignalHeight': heights})
        params = _KIND_PARAMS.get(kind, _KIND_PARAMS['kde_smooth'])

        sns.set_theme(style='white')
        g = sns.jointplot(data=df, x='DistToPodo', y='RelativeSignalHeight', **params)
        ax_x, ax_y = g.ax_marg_x, g.ax_marg_y

        sns.histplot(distances, ax=ax_x, color=_SPINE_COLOR, kde=False, alpha=_HIST_ALPHA)
        sns.histplot(y=heights, ax=ax_y, color=_SPINE_COLOR, kde=False, alpha=_HIST_ALPHA)

        std_x, std_y = float(np.std(distances)), float(np.std(heights))
        med_x, med_y = float(np.median(distances)), float(np.median(heights))
        mean_x, mean_y = float(np.mean(distances)), float(np.mean(heights))

        ax_x.axvline(mean_x - std_x, color=_STD_LINE_COLOR, linestyle=_STD_LINE_STYLE, linewidth=_STD_LINE_WIDTH)
        ax_x.axvline(mean_x + std_x, color=_STD_LINE_COLOR, linestyle=_STD_LINE_STYLE, linewidth=_STD_LINE_WIDTH)
        ax_y.axhline(mean_y - std_y, color=_STD_LINE_COLOR, linestyle=_STD_LINE_STYLE, linewidth=_STD_LINE_WIDTH)
        ax_y.axhline(mean_y + std_y, color=_STD_LINE_COLOR, linestyle=_STD_LINE_STYLE, linewidth=_STD_LINE_WIDTH)

        ax_x.axvline(med_x, color=_MEDIAN_LINE_COLOR, linewidth=_MEDIAN_LINE_WIDTH)
        ax_y.axhline(med_y, color=_MEDIAN_LINE_COLOR, linewidth=_MEDIAN_LINE_WIDTH)

        ax_x.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        ax_y.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

        title = _FIGURE_TITLE_CONTROL if is_control else _FIGURE_TITLE_TREATMENT
        g.figure.suptitle(title, fontsize=16)
        g.figure.subplots_adjust(top=0.95)
        g.ax_joint.set_xlabel('Distance to Podosome [μm]')
        g.ax_joint.set_ylabel('Relative Signal Height')
        g.ax_joint.grid(False)
        g.ax_joint.axhline(y=_PODO_APEX_Y, color=_PODO_APEX_COLOR, linestyle=(0, (3, 3)), linewidth=0.8)
        g.ax_joint.text(
            x=g.ax_joint.get_xlim()[1] * 0.8, y=_PODO_APEX_Y + 0.02,
            s=_PODO_APEX_LABEL, fontsize=12, color=_PODO_APEX_COLOR, fontweight='medium',
        )
        g.figure.text(
            0.8, 0.14, f'n = {len(distances)}', fontsize=12, ha='right', va='top',
            bbox={'facecolor': 'none', 'edgecolor': 'black', 'boxstyle': 'round,pad=0.5'},
        )
        ax_x.text(
            0.05, 0.8, f'Std: {std_x:.2f}\nMedian: {med_x:.2f}',
            transform=ax_x.transAxes, fontsize=11, ha='left', va='top',
            bbox={'facecolor': 'none', 'edgecolor': 'black', 'boxstyle': 'round,pad=0.5'},
        )
        ax_y.text(
            0.6, 0.98, f'Std: {std_y:.2f}\nMedian: {med_y:.2f}',
            transform=ax_y.transAxes, fontsize=11, ha='center', va='bottom',
            bbox={'facecolor': 'none', 'edgecolor': 'black', 'boxstyle': 'round,pad=0.5'},
        )

        if save_path is not None:
            g.savefig(str(save_path), dpi=300, bbox_inches='tight')

        if show:
            plt.show()
        else:
            plt.close()

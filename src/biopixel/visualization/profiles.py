"""ProfileVisualizer — heatmap of podosome radial intensity profiles."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from biopixel.models.results import PodosomeProfileResult

_DEFAULT_CMAP: str = 'afmhot'
_TICK_FONTSIZE: int = 16
_COLORBAR_FONTSIZE: int = 16
_STATBOX_FONTSIZE: int = 16
_SAVE_DPI: int = 600
_NUM_TICKS: int = 5
_Z_AXIS_RANGE: tuple[float, float] = (2.25, -2.25)
_XY_AXIS_RANGE: tuple[float, float] = (-2.5, 2.5)


class ProfileVisualizer:
    """Render a heatmap of the mean radial intensity profile.

    Mirrors the profile left-right to produce a symmetric display matching the
    radial geometry, then overlays axis ticks in physical units and a statistics box.

    Attributes:
        result: Profile result to render.
        cmap: Matplotlib colormap name.
    """

    def __init__(
        self,
        result: PodosomeProfileResult,
        cmap: str = _DEFAULT_CMAP,
    ) -> None:
        """Initialise the visualizer.

        Args:
            result: PodosomeProfileResult containing the averaged profile and counts.
            cmap: Colormap applied to the heatmap.
        """
        self._result = result
        self._cmap = cmap

    def render(
        self,
        save_path: Optional[Path | str] = None,
        show: bool = False,
    ) -> None:
        """Render and optionally save the profile heatmap.

        Args:
            save_path: If provided, save the figure to this path at 600 DPI.
            show: If True, display the figure interactively.
        """
        profiles = self._result.mean_radial_profile
        if profiles.size == 0:
            print(f'ProfileVisualizer: No profiles available for {self._result.profile_name!r}')
            return

        mirrored = np.hstack([np.fliplr(profiles), profiles])

        fig, ax = plt.subplots(figsize=(10, 6))
        cax = ax.imshow(mirrored, cmap=self._cmap, aspect='auto')

        cbar = plt.colorbar(cax, label='')
        cbar.ax.tick_params(labelsize=_COLORBAR_FONTSIZE)

        ax.set_title(f'Radial Intensity Profiles of {self._result.profile_name} Signals')
        ax.set_xlabel('Relative Distance to Podosome Core (x/y)')
        ax.set_ylabel('Relative Distance to Podosome Core (z)')

        y_min, y_max = ax.get_ylim()
        y_ticks = np.linspace(y_min, y_max, _NUM_TICKS)
        y_labels = [f'{v:.2f}' for v in np.linspace(*_Z_AXIS_RANGE, _NUM_TICKS)]
        y_labels[0] = ''
        y_labels[-1] = ''
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_labels)

        x_min, x_max = ax.get_xlim()
        x_ticks = np.linspace(x_min, x_max, _NUM_TICKS)
        x_labels = [f'{v:.2f}' for v in np.linspace(*_XY_AXIS_RANGE, _NUM_TICKS)]
        x_labels[0] = ''
        x_labels[-1] = ''
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)

        ax.invert_yaxis()
        ax.tick_params(axis='both', which='major', labelsize=_TICK_FONTSIZE)

        stats_text = (
            f'n Podosomes: {self._result.podosome_count}\n'
            f'Radial Samples: {self._result.radial_profiles_count}'
        )
        ax.text(
            0.97, 0.03, stats_text,
            transform=ax.transAxes,
            fontsize=_STATBOX_FONTSIZE,
            verticalalignment='bottom',
            horizontalalignment='right',
            bbox={'boxstyle': 'round,pad=0.2', 'facecolor': 'lightgrey', 'alpha': 0.6, 'edgecolor': 'none'},
        )

        if save_path is not None:
            plt.savefig(str(save_path), dpi=_SAVE_DPI, bbox_inches='tight')

        if show:
            plt.show()
        else:
            plt.close()

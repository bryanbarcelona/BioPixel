"""Private image projection utility — z-projection and channel selection for TIF stacks.

ImageProjector is used internally by PlaSignalFinder and is not part of the public API.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Literal, Optional, Union

import numpy as np
import tifffile
from PIL import Image


class ImageProjector:
    """Multi-dimensional image processor providing z-projection and channel selection.

    Accepts a TIFF file path or a NumPy array (2D–5D), standardises to 5D TZCYX
    internally, and can generate maximum, mean, or sum projections over any subset
    of time points, z-slices, and channels.

    Attributes:
        image_data: Standardised 5D tensor in (T, Z, C, Y, X) format.
        output_folder: Directory where projections are saved.
        metadata: Dict of image metadata (x_res, y_res, imagej_meta).
    """

    def __init__(self, input_data: Union[str, np.ndarray]) -> None:
        """Initialise from a TIFF file path or a NumPy array.

        Args:
            input_data: Absolute TIFF file path or NumPy array (2D–5D).

        Raises:
            ValueError: If input_data is neither a string path nor an ndarray,
                or if the array has more than 5 dimensions.
        """
        self._projections: Optional[dict[str, np.ndarray]] = None
        self.metadata: dict = {}
        self._tif_path: Optional[str] = None
        self._base_name: str = 'projection'

        if isinstance(input_data, str):
            self._init_from_tiff(input_data)
        elif isinstance(input_data, np.ndarray):
            self._init_from_array(input_data)
        else:
            raise ValueError('input_data must be a file path string or a NumPy array')

        self._standardize_shape()
        self._initialize_folders()

    @property
    def image_data(self) -> np.ndarray:
        """Standardised 5D image tensor (T, Z, C, Y, X)."""
        return self._image_data

    @property
    def output_folder(self) -> str:
        """Output directory for saved projections."""
        return self._output_folder

    @output_folder.setter
    def output_folder(self, path: str) -> None:
        if os.path.isabs(path):
            self._output_folder = path
        else:
            base = os.path.dirname(self._tif_path) if self._tif_path else os.getcwd()
            self._output_folder = os.path.join(base, path)
        os.makedirs(self._output_folder, exist_ok=True)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def project(
        self,
        projection_type: Literal['max', 'mean', 'sum'] = 'max',
        z_range: Union[str, tuple[int, int], list[int]] = 'all',
        selected_z: Optional[list[int]] = None,
        channel_range: Union[str, tuple[int, int], list[int]] = 'all',
        selected_channels: Optional[list[int]] = None,
        time_range: Union[str, tuple[int, int], list[int]] = 'all',
        selected_time: Optional[list[int]] = None,
        separate_time: bool = True,
        separate_channels: bool = True,
        separate_z: bool = False,
    ) -> None:
        """Compute projections with full dimension control.

        Results are stored internally and written to disk via :meth:`save_projections`.

        Args:
            projection_type: Reduction operation — 'max', 'mean', or 'sum'.
            z_range: 'all', a (start, end) inclusive tuple, or an explicit index list.
            selected_z: Explicit z-slice indices (takes priority over z_range).
            channel_range: 'all', a (start, end) tuple, or an explicit index list.
            selected_channels: Explicit channel indices (takes priority over channel_range).
            time_range: 'all', a (start, end) tuple, or an explicit index list.
            selected_time: Explicit time indices (takes priority over time_range).
            separate_time: Keep time points as separate projections when True.
            separate_channels: Keep channels as separate projections when True.
            separate_z: Keep z-slices as separate projections when True.
        """
        processed = self._process_tensor(
            time_range=time_range, selected_time=selected_time,
            z_range=z_range, selected_z=selected_z,
            channel_range=channel_range, selected_channels=selected_channels,
            separate_time=separate_time, separate_channels=separate_channels,
            separate_z=separate_z,
        )

        self._projections = {}
        proj_func = self._get_projection_function(projection_type)

        for t_idx, time_slice in enumerate(processed):
            for c_idx, channel_slice in enumerate(time_slice):
                for z_idx, z_slice in enumerate(channel_slice):
                    proj = proj_func(z_slice, axis=0)
                    tags = self._build_dimension_tags(
                        t_idx, c_idx, z_idx,
                        num_time=len(processed),
                        num_channels=len(time_slice),
                        num_z=len(channel_slice),
                    )
                    self._projections[f'{self._base_name}{tags}'] = proj

    def save_projections(
        self,
        fmt: Literal['tif', 'png'] = 'tif',
        overwrite: bool = False,
        include_metadata: bool = True,
    ) -> list[str]:
        """Write all computed projections to disk.

        Args:
            fmt: Output format ('tif' or 'png').
            overwrite: Overwrite existing files when True.
            include_metadata: Embed ImageJ metadata in TIFF files.

        Returns:
            List of saved absolute file paths.

        Raises:
            RuntimeError: If :meth:`project` has not been called yet.
        """
        if not self._projections:
            warnings.warn('No projections available — call project() first.', UserWarning, stacklevel=2)
            return []

        saved: list[str] = []
        for name, data in self._projections.items():
            if data.ndim != 2:
                warnings.warn(f'Skipping non-2D data for {name!r}', UserWarning, stacklevel=2)
                continue
            full_path = self._generate_filename(name, fmt, overwrite)
            self._save_image_data(data, full_path, fmt, include_metadata=include_metadata)
            saved.append(full_path)
        return saved

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_from_tiff(self, tif_path: str) -> None:
        """Load image data and metadata from a TIFF file via imagetensors."""
        from imagetensors import ImageReader

        for img in ImageReader(tif_path):
            self._image_data = img.array
            imagej_meta = img.metadata.to_imagej_metadata()
            self.metadata = {
                'x_res': imagej_meta.get('x_resolution', 1.0),
                'y_res': imagej_meta.get('y_resolution', 1.0),
                'imagej_meta': imagej_meta,
            }
            break  # only the first image is needed for TIF stacks

        self._tif_path = tif_path
        self._base_name = Path(tif_path).stem

    def _init_from_array(self, array: np.ndarray) -> None:
        """Initialise from a raw NumPy array."""
        self._image_data = array
        self.metadata = {'x_res': 1.0, 'y_res': 1.0}
        self._base_name = 'array_data'

    def _standardize_shape(self) -> None:
        """Pad dimensions to 5D (T, Z, C, Y, X) if the input has fewer axes."""
        ndim = self._image_data.ndim
        if ndim == 2:
            self._image_data = self._image_data[np.newaxis, np.newaxis, np.newaxis]
        elif ndim == 3:
            self._image_data = self._image_data[np.newaxis, :, np.newaxis]
        elif ndim == 4:
            self._image_data = self._image_data[np.newaxis]
        elif ndim != 5:
            raise ValueError(f'Unsupported array shape {self._image_data.shape!r}')

    def _initialize_folders(self) -> None:
        base = os.path.dirname(self._tif_path) if self._tif_path else os.getcwd()
        self.output_folder = os.path.join(base, 'projections')

    def _process_tensor(self, **dim_params: object) -> list:
        t_dim, z_dim, c_dim = self._image_data.shape[:3]

        t_idx = self._get_dim_indices(t_dim, dim_params.get('time_range', 'all'), dim_params.get('selected_time'), 'time')
        z_idx = self._get_dim_indices(z_dim, dim_params.get('z_range', 'all'), dim_params.get('selected_z'), 'z')
        c_idx = self._get_dim_indices(c_dim, dim_params.get('channel_range', 'all'), dim_params.get('selected_channels'), 'channel')

        t_ix, z_ix, c_ix = np.ix_(t_idx, z_idx, c_idx)
        sliced = self._image_data[t_ix, z_ix, c_ix, :, :]

        return self._split_tensor_layers(
            sliced,
            bool(dim_params.get('separate_time', True)),
            bool(dim_params.get('separate_channels', True)),
            bool(dim_params.get('separate_z', False)),
        )

    def _get_dim_indices(
        self,
        dim_size: int,
        range_spec: object,
        selected: object,
        dim_name: str,
    ) -> tuple[int, ...]:
        if selected is not None:
            return self._validate_indices(list(selected), dim_size, dim_name)  # type: ignore[arg-type]
        if isinstance(range_spec, str) and range_spec.lower() == 'all':
            return tuple(range(dim_size))
        if isinstance(range_spec, (list, tuple)):
            if len(range_spec) == 2:
                start, end = sorted(range_spec)
                return tuple(range(int(start), int(end) + 1))
            return self._validate_indices(list(range_spec), dim_size, dim_name)  # type: ignore[arg-type]
        return tuple(range(dim_size))

    def _validate_indices(self, indices: list[int], dim_size: int, dim_name: str) -> tuple[int, ...]:
        validated: list[int] = []
        for idx in indices:
            clamped = max(0, min(idx, dim_size - 1))
            if idx != clamped:
                warnings.warn(f'Clamping {dim_name} index {idx} → {clamped}', UserWarning, stacklevel=3)
            validated.append(clamped)
        return tuple(sorted(set(validated)))

    def _split_tensor_layers(
        self,
        tensor: np.ndarray,
        split_t: bool,
        split_c: bool,
        split_z: bool,
    ) -> list:
        _T, _Z, C, _H, _W = tensor.shape

        time_slices = [tensor[t] for t in range(_T)]
        if not split_t:
            time_slices = [np.concatenate(time_slices, axis=0)]

        channel_slices = []
        for t_slice in time_slices:
            n_z = t_slice.shape[0]
            c_slices = [t_slice[:, c] for c in range(C)]
            if not split_c:
                c_slices = [np.concatenate(c_slices, axis=0)]
                n_z = c_slices[0].shape[0]
            channel_slices.append(c_slices)

        final: list = []
        for c_slice in channel_slices:
            z_groups: list = []
            for ch in c_slice:
                z_stack = [np.expand_dims(ch[z], 0) for z in range(ch.shape[0])]
                if not split_z:
                    z_stack = [np.concatenate(z_stack, axis=0)]
                z_groups.append(z_stack)
            final.append(z_groups)

        return final

    def _get_projection_function(self, projection_type: str):  # noqa: ANN202
        mapping = {'max': np.max, 'mean': np.mean, 'sum': np.sum}
        func = mapping.get(projection_type.lower())
        if func is None:
            warnings.warn(f'Unknown projection type {projection_type!r}, falling back to max', UserWarning, stacklevel=2)
            return np.max
        return func

    def _build_dimension_tags(
        self,
        t_idx: int,
        c_idx: int,
        z_idx: int,
        num_time: int,
        num_channels: int,
        num_z: int,
    ) -> str:
        parts: list[str] = []
        if num_time > 1:
            parts.append(f'_t{t_idx}')
        if num_channels > 1:
            parts.append(f'_c{c_idx}')
        if num_z > 1:
            parts.append(f'_z{z_idx}')
        return ''.join(parts)

    def _generate_filename(self, base_name: str, fmt: str, overwrite: bool) -> str:
        ext = fmt.lower()
        base = os.path.join(self._output_folder, f'{base_name}.{ext}')
        if overwrite or not os.path.exists(base):
            return base
        counter = 1
        while True:
            candidate = os.path.join(self._output_folder, f'{base_name}_{counter:02d}.{ext}')
            if not os.path.exists(candidate):
                return candidate
            counter += 1

    def _save_image_data(
        self,
        data: np.ndarray,
        path: str,
        fmt: str,
        include_metadata: bool = True,
    ) -> None:
        fmt = fmt.lower()
        if fmt == 'tif':
            meta = self.metadata.get('imagej_meta', {}) if include_metadata else {}
            tifffile.imwrite(path, data, metadata=meta)
        elif fmt == 'png':
            Image.fromarray(data).save(path)
        else:
            raise ValueError(f'Unsupported format {fmt!r}')

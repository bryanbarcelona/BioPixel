# BioPixel — Architecture Reference

This document describes the package design, module responsibilities, and key architectural
decisions. It is intended as both a developer reference and the technical foundation for
the methods section of the associated publication.

---

## Package Overview

BioPixel is a Python library for automated quantitative analysis of macrophage podosome
microscopy images. It provides two primary analysis workflows:

1. **PLA (Proximity Ligation Assay) Spatial Mapping** — detects protein–protein interaction
   signals and maps their spatial distribution relative to podosome architecture.
2. **3D Radial Intensity Profiling** — extracts normalized radial intensity profiles around
   podosome centroids across z-stacks, enabling quantitative subdomain-level localization.

---

## Data Flow

```
Microscopy file (.lif / .czi / .nd / .oib / .tif)
        │
        ▼
 imagetensors.ImageReader
 (yields ImageData: 5D array TZCYX + Metadata)
        │
        ▼
 MacrophageSegmentor          ← Cellpose-based 2D cell segmentation
 .blackout_non_mask_areas()   ← yields per-cell cropped arrays
        │
        ├─── PLA workflow ──────────────────────────────────────────────┐
        │                                                               │
        ▼                                                               │
 PlaSignalMapper.analyze()                                             │
   ├─ PodosomeSegmentor.segment()     ← 2D→3D podosome detection       │
   ├─ Podosome3DAssembler.assemble()  ← builds 3D podosome objects     │
   └─ PlaSignalFinder.find()          ← detects PLA puncta             │
        │                                                               │
        ▼                                                               │
 PLACellResult → PLAExperimentResult                                   │
        │                                                               │
        ▼                                                               │
 PlaVisualizer.render()               ← KDE spatial distribution plot  │
        │                                                               │
        └───────────────────────────────────────────────────────────────┘

        ├─── Profiling workflow ────────────────────────────────────────┐
        │                                                               │
        ▼                                                               │
 PodosomeSegmentor.segment()                                           │
 Podosome3DAssembler.assemble()                                        │
 RadialProfiler.analyze()            ← Numba-JIT radial extraction     │
        │                                                               │
        ▼                                                               │
 PodosomeProfileResult                                                 │
        │                                                               │
        ▼                                                               │
 ProfileVisualizer.render()          ← heatmap of radial profiles      │
        │                                                               │
        └───────────────────────────────────────────────────────────────┘
```

---

## Package Layout

```
src/biopixel/
├── __init__.py          Public API surface
├── _cli.py              Private CLI implementation (entry point: biopixel._cli:main)
├── __main__.py          Enables: python -m biopixel
│
├── config.py            DetectionConfig, ModelRegistry, module-level Final constants
│
├── models/              Pure domain data — no business logic, no I/O
│   ├── signal.py        Signal — detected PLA punctum with geometry attributes
│   ├── podosome.py      Podosome, SliceData, PodosomeCellResult
│   └── results.py       PLACellResult, PLAExperimentResult, PodosomeProfileResult
│
├── detection/           Segmentation and signal-finding engines
│   ├── _image_utils.py  _extract_channel(), _find_max_intensity_slice() — shared utilities
│   ├── cellpose.py      CellposeSegmentor — thin wrapper over Cellpose model inference
│   ├── macrophage.py    MacrophageSegmentor — 2D cell detection + per-cell cropping
│   ├── podosome/
│   │   ├── _segmentor.py   PodosomeSegmentor — 2D→3D podosome detection pipeline
│   │   └── _assembler.py   Podosome3DAssembler — builds typed 3D podosome objects from masks
│   └── _signals.py      PlaSignalFinder — multi-stage PLA punctum detection
│
├── analysis/            Scientific algorithms operating on domain objects
│   ├── pla.py           PlaSignalMapper — maps PLA signals to podosome geometry
│   └── radial_profiles.py  RadialProfiler — Numba-JIT 3D radial intensity extraction
│
├── pipeline/            High-level orchestration of full experiment workflows
│   ├── experiment.py    Experiment, ChannelConfig, ChannelPlan — typed config dataclasses
│   ├── discovery.py     ExperimentDiscovery Protocol + PerFileDiscovery, PerFolderDiscovery,
│   │                    PatternDiscovery strategies
│   ├── pla.py           PlaPipeline — PLA experiment orchestration + caching
│   └── profiling.py     ProfilingPipeline — podosome profiling orchestration + caching
│
├── visualization/       Result rendering — class-first, result injected at construction
│   ├── pla.py           PlaVisualizer — KDE joint plot of signal spatial distribution
│   └── profiles.py      ProfileVisualizer — heatmap of radial intensity profiles
│
└── _internal/           Private implementation utilities not part of the public API
    ├── projection.py    ImageProjector — z-projection and channel selection for TIF stacks
    └── image_tools.py   normalize_to_uint8, save_tif, get_ranges
```

---

## Key Design Decisions

### 1. imagetensors as a First-Class Dependency

BioPixel reads microscopy files via the
[imagetensors](https://github.com/bryanbarcelona/imagetensors) PyPI package, which provides
a unified `ImageReader` factory for Leica LIF, Zeiss CZI, Nikon ND, Olympus OIB, and TIFF
formats. All yielded images are standardized 5D NumPy arrays in TZCYX order.

No adapter layer. Callers use `imagetensors.ImageReader` directly:

```python
from imagetensors import ImageReader

for img in ImageReader('experiment.lif'):
    process(img.array)  # np.ndarray, shape (T, Z, C, Y, X)
```

### 2. Experiment Discovery: Strategy Pattern

The experiment orchestration layer uses the
[Strategy Pattern](https://en.wikipedia.org/wiki/Strategy_pattern) to decouple how files
are grouped into experiments from how those experiments are processed:

```python
# Protocol — any class with this method can be used
class ExperimentDiscovery(Protocol):
    def discover(self, root: Path, channel_plan: ChannelPlan) -> Iterator[Experiment]: ...

# Three built-in strategies
PerFileDiscovery()     # each microscopy file = one experiment
PerFolderDiscovery()   # each folder = one experiment (default)
PatternDiscovery(r'^(\w+)_')  # group files by filename regex match

# Inject at construction — no manual mode-switching
pipeline = ProfilingPipeline(path, channel_plan, discovery=PerFileDiscovery())
```

### 3. Dependency Injection for Detection Configuration

All detector classes accept a `DetectionConfig` dataclass at construction, rather than
accepting 10+ positional arguments. Configuration is frozen (`frozen=True`), making
instances safe to share and cache. CUDA detection is lazy (`@cached_property`):

```python
config = DetectionConfig(model='podosomes', flow_threshold=0.4)
segmentor = PodosomeSegmentor(image, config=config)
```

### 4. Class-First Visualization

Visualizers hold the result at construction and render on demand, rather than being static
method namespaces. This enables configuration injection and multiple render calls:

```python
PlaVisualizer(result).render(kind='kde_smooth', save_path=output / 'pla.png')
ProfileVisualizer(result).render(cmap='viridis', save_path=output / 'profile.png')
```

### 5. CLI is Private

The command-line interface lives in `biopixel._cli` (private module). The importable library
(`import biopixel`) exposes only scientific API. `uvx biopixel` and `python -m biopixel`
invoke the CLI via the `[project.scripts]` entry point.

---

## Public API

```python
import biopixel

# Image reading (via imagetensors)
from imagetensors import ImageReader

# Experiment orchestration
biopixel.pla_analysis_run(path, output_path)
biopixel.podosome_profile_run(path, output_path, discovery=biopixel.PerFolderDiscovery())

# Discovery strategies
biopixel.PerFileDiscovery
biopixel.PerFolderDiscovery
biopixel.PatternDiscovery

# Channel layout
biopixel.ChannelPlan({'F-Actin': 0, 'Drebrin': 1})

# Visualization
biopixel.PlaVisualizer(result).render(save_path=...)
biopixel.ProfileVisualizer(result).render(save_path=...)
```

---

## Naming Rationale

| Name | Domain meaning |
|---|---|
| `CellposeSegmentor` | Wraps Cellpose for segmentation (not generic detection) |
| `MacrophageSegmentor` | 2D cell-level segmentation specific to macrophages |
| `PodosomeSegmentor` | 2D-to-3D podosome segmentation pipeline |
| `Podosome3DAssembler` | Assembles typed Podosome objects from 3D binary masks |
| `PlaSignalFinder` | Finds PLA puncta (not generic signals) |
| `PlaSignalMapper` | Maps found PLA signals onto podosome spatial coordinates |
| `RadialProfiler` | Extracts radial intensity profiles around podosome centroids |
| `PlaPipeline` | End-to-end PLA experiment orchestration |
| `ProfilingPipeline` | End-to-end podosome profiling orchestration |
| `ModelRegistry` | Registry of trained Cellpose model paths |
| `DetectionConfig` | Frozen configuration for Cellpose-based detection |

---

## Dependencies

| Package | Role |
|---|---|
| `imagetensors` | Microscopy file reading (LIF, CZI, ND, OIB, TIF) |
| `cellpose` | Generalist cell segmentation neural network |
| `torch` | GPU acceleration for Cellpose inference |
| `numba` | JIT compilation for radial profile extraction |
| `numpy` | Core array operations |
| `opencv-python` | Contour detection, morphological operations |
| `scikit-image` | Peak detection (`peak_local_max`) |
| `matplotlib` / `seaborn` | Publication-ready visualization |
| `pandas` | Tabular data for visualization |
| `platformdirs` | Cross-platform user data directory for model storage |

---

## Citation

If you use BioPixel in your research, please cite:

**Barcelona, B.G.J.** (2025). *BioPixel Reveals How Podosomes and Microtubule +TIPs Regulate
Intracellular Transport.* Doctoral dissertation, University of Hamburg. Hamburg, Germany.

BioPixel uses Cellpose for segmentation — please also cite:

- Stringer et al. (2021). Cellpose. *Nature Methods*, 18, 100–106.
- Pachitariu & Stringer (2022). Cellpose 2.0. *Nature Methods*, 19, 1634–1641.
- Stringer & Pachitariu (2025). Cellpose3. *Nature Methods*.

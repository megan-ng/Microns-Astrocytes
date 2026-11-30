# MICrONS Astrocytes

A Python toolkit for working with astrocyte data from the MICrONS dataset.

This repository contains reusable functions and example scripts for retrieving, processing, and analyzing MICrONS electron microscopy (EM) data and astrocyte segmentations. It supports the extraction of image subvolumes, generation of segmentation masks, 3D screening of an astrocyte to choose a region of interest, and downstream analysis of astrocyte morphology and relationships with other cells.

## Repository Structure

```text
Microns-Astrocytes/
│
├── microns_astro/      # The library: import and reuse these functions
├── examples/           # Runnable scripts showing how to use the library
├── docs/               # Documentation on how to use library
├── pyproject.toml      # Package definition and dependencies
├── requirements.txt    # Pinned snapshot of one working environment
├── .gitignore          # Files and directories excluded from Git
└── README.md           # Project documentation
```

The library is the product; `examples/` just shows ways to use it. Every example is a few lines of "build a `Config`, call a function".

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/megan-ng/Microns-Astrocytes.git
cd Microns-Astrocytes
```

### 2. Create a virtual environment

Python 3.10 or newer is required (3.11 recommended).

```bash
python3.11 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
python --version
```

### 3. Install the project

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e ".[all]"
```

### 4. CAVEclient Setup (first time only)

The Connectome Annotation Versioning Engine (CAVE) is a suite of tools developed at the Allen Institute and Seung Lab to manage large connectomics data. The CAVEclient is the main way to programmatically access the MICrONS data using Python. See how to access the MICrONS data with CAVEclient [here](https://tutorial.microns-explorer.org/quickstart_notebooks/01-caveclient-setup.html).

## Quickstart

Run everything from the repository root with the virtual environment active.

**A. Download one EM + mask pair, and visualize one mesh**
```bash
python examples/download_em_mask_mesh_demo.py
```

**B. Generate many tiles automatically**
```bash
python examples/generate_subvols.py --astro-id 864691136364261346 --target-written 5
```
Tiles are accepted only if they contain proofread astrocytes and no unproofread ones. See [How tiles are chosen](#how-tiles-are-chosen).

## Settings

Everything tunable lives in `microns_astro/config.py` (`Config`). Build a new one instead of editing globals:

```python
from microns_astro.config import Config
from microns_astro.pipeline import run

run(Config(astro_id=864691136364261346, target_written=5, subvolume_size=(512, 512, 64)))
```

Outputs go to `output/<astro_id>/` and caches to `cache/` (both ignored by git). Change them with `out_dir_base` and `cache_root`.

## How tiles are chosen

For each candidate tile (laid over the astrocyte's mesh), cheap tests run first and expensive ones last:

1. Skip tiles already rejected in earlier runs (`rejected_tiles.txt`).
2. Skip tiles touched by nearby unproofread astrocyte meshes.
3. Read the tile at a coarse mip; reject it if an unproofread astrocyte is visible.
4. Download the full-resolution segmentation. Require at least one proofread astrocyte and no unproofread ones.
5. Build the mask (all proofread astrocytes in the tile), download the EM, and write the TIFF pair.

The cell-type table is the source of truth for who counts as an astrocyte, so the guarantee holds only as far as that table does.

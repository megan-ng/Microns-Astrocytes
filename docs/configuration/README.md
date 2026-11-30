# Configuration reference

This guide documents the settings in [`microns_astro/config.py`](../../microns_astro/config.py). `Config` is a frozen dataclass: create a new instance with keyword overrides rather than changing a shared configuration object. The defaults below are those declared by the class.

```python
from microns_astro.config import Config
from microns_astro.pipeline import run

cfg = Config(
    astro_id=864691136364261346,
    subvolume_size=(512, 512, 64),
    target_written=5,
)
run(cfg)
```

## Dataset and astrocyte selection

| Setting | Default | Description |
| --- | --- | --- |
| `datastack_name` | `"minnie65_public"` | CAVE datastack name used to connect to the MICrONS dataset. |
| `datastack_version` | `1926` | Materialization/version used for the dataset tables and segmentation snapshot. It also distinguishes versioned mesh and ID-table caches. |
| `celltype_table` | `"aibs_metamodel_celltypes_v661"` | CAVE table used to look up classified cell and astrocyte IDs. |
| `astro_id` | `864691136364261346` | Explicit root ID to process. When not `None`, this takes precedence over `astro_index`. Set it to `None` to select by index or process the full proofread list. |
| `astro_index` | `None` | Zero-based index into the proofread astrocyte ID list. Used only when `astro_id` is `None`. If both are `None`, all proofread astrocytes are processed. An out-of-range index raises `IndexError`. |

## Tiling and mesh selection

| Setting | Default | Description |
| --- | --- | --- |
| `subvolume_size` | `(1024, 1024, 128)` | Tile dimensions in voxels, in `(x, y, z)` order at `mip`. Only full-size tiles are kept, so tiles truncated by the mesh bounding box are discarded. |
| `pad_vox` | `0` | Number of voxels by which to expand the target mesh bounding box in every direction before tiling. |
| `mesh_lod` | `None` | Level of detail for the target astrocyte mesh used to establish its bounding box and candidate tiles. `None` requests the full-resolution mesh; an integer requests that mesh LOD. |
| `mip` | `0` | CloudVolume mip level used for volume coordinates, tile dimensions, segmentation/EM access, and mesh-vertex conversion. Coordinates and `subvolume_size` are interpreted at this level. |
| `use_mesh_prefilter` | `True` | Keep only full-size tiles that contain at least one target-mesh vertex. Disable to process every full tile in the target mesh's bounding box. |
| `align_to_chunks` | `True` | Snap the tile-grid origin down to a common storage-chunk boundary for the image and segmentation volumes. Disable to start the grid at the raw mesh bounding-box minimum. |
| `sample_n` | `None` | Optional maximum number of candidate tiles to sample after the configured tile filters. `None` means no sampling; a non-positive value also does not activate sampling in the current pipeline. |
| `seed` | `0` | Random seed used when `sample_n` limits the candidate tiles, making the sample repeatable for the same candidate ordering. |

## Prefilters and caches

| Setting | Default | Description |
| --- | --- | --- |
| `cache_root` | `"./cache"` | Root directory for local data caches. Cache directories are derived from this path; the configuration class computes their names but does not create them. |
| `use_reject_cache` | `True` | Reuse rejected tile start coordinates from `rejected_tiles.txt` in each astrocyte output directory. The cache is associated with the datastack version, tile size, grid origin, and mip. |
| `use_neighbor_prefilter` | `True` | Before downloading full tile data, reject tiles touched by meshes of nearby unproofread astrocytes. This is a conservative early filter; the later coarse and full-resolution checks still determine tile acceptance. |
| `neighbor_mesh_lod` | `3` | Mesh LOD requested for unproofread-neighbor prefilter meshes. If that LOD cannot be fetched, the code tries the full-resolution mesh. |
| `neighbor_margin_nm` | `20000` | Search margin in nanometers around the target bounding box for locating unproofread astrocyte soma positions whose meshes should be checked. |
| `check_mip` | `3` | Coarse segmentation mip used for the inexpensive unproofread-astrocyte check. Set to `None` to disable this check. If the requested mip is unavailable, the pipeline disables it with a warning. |
| `target_written` | `1` | Stop processing this astrocyte once this many tiles are written or already exist. `None` or a false value disables the early-stop limit. |
| `cache_target_mesh` | `True` | Read and write the target mesh vertices and bounding box in the local cache. |
| `cache_neighbor_meshes` | `True` | Read and write neighbor meshes in the local cache. The same flag also controls caching of meshes used by the screening/viewer code. |
| `cache_id_tables` | `True` | Read and write local caches of proofread astrocyte IDs and cell-type IDs. |

## Output and compression

| Setting | Default | Description |
| --- | --- | --- |
| `out_dir_base` | `"./output"` | Base directory for generated files. Each astrocyte's output directory is `<out_dir_base>/<astro_id>/`. |
| `img_compression` | `"zlib"` | TIFF compression codec for EM image stacks. Set to `None` or an empty value to write without compression. |
| `img_compression_level` | `1` | Compression level passed to the TIFF writer for the image. `None` omits the level argument. The writer may retry without it if the installed TIFF library does not support it. |
| `mask_compression` | `"zlib"` | TIFF compression codec for mask stacks. Set to `None` or an empty value to write without compression. The image compression level is not applied to masks. |

Tile pairs are written as TIFF stacks with array axes `(z, y, x)`, although tile coordinates and `subvolume_size` use `(x, y, z)`.

## Acceptance and tile filtering

| Setting | Default | Description |
| --- | --- | --- |
| `unknown_frac_max` | `None` | Optional maximum fraction of all tile voxels occupied by non-background segment IDs absent from the cell-type table. A tile exceeding the threshold is rejected as unverified. `None` disables this rule. |
| `min_mask_fraction` | `None` | Optional minimum fraction of all tile voxels occupied by proofread astrocyte IDs (the mask coverage). A tile below the threshold is rejected as sparse. `None` disables this rule. |
| `drop_outermost_tiles` | `False` | If enabled, remove tiles along the outer edges of the candidate tile grid after the earlier prefilters. |
| `outermost_tile_distance` | `1` | Number of tile layers to remove from each outer edge when `drop_outermost_tiles` is enabled. `1` removes the outermost layer; larger values remove more layers. |
| `log_every_tile` | `True` | Print a status and timing line for each processed tile. Disable to suppress these per-tile lines. |

Fractions used by `unknown_frac_max` and `min_mask_fraction` are in the range 0–1 (for example, `0.05` means 5%). The standard tile checks still require at least one proofread astrocyte and reject tiles containing unproofread astrocytes; these settings add optional quality thresholds rather than replacing those checks.

## Derived paths

These are read-only properties/methods, not constructor parameters. They are computed from the settings above, and accessing them does not create directories.

| Property or method | Result |
| --- | --- |
| `id_cache_dir` | `<cache_root>/id_tables_v<datastack_version>` |
| `neighbor_mesh_dir` | `<cache_root>/neighbor_meshes` |
| `target_mesh_dir` | `<cache_root>/target_meshes` |
| `view_mesh_dir` | `<cache_root>/view_meshes` |
| `out_dir(astro_id)` | `<out_dir_base>/<astro_id>` |

## Examples of useful overrides

Process a specific astrocyte and stop after five successful or pre-existing tile pairs:

```python
cfg = Config(astro_id=864691136364261346, target_written=5)
```

Choose an astrocyte by its position in the proofread list and use smaller tiles:

```python
cfg = Config(astro_id=None, astro_index=0,
             subvolume_size=(512, 512, 64))
```

Disable coarse and neighbor prefilters, sample a reproducible subset, and apply an optional mask coverage threshold:

```python
cfg = Config(use_neighbor_prefilter=False, check_mip=None,
             sample_n=20, seed=7, min_mask_fraction=0.01)
```

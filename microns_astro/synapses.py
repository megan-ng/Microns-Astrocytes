"""Candidate-synapse extraction and neuron-to-astrocyte mesh distances.

Candidate selection uses distance to astrocyte mesh vertices as a broad-phase
filter. Saved per-neuron-vertex distances are measured to the astrocyte surface.
The materialization query can be cached at a broad radius, then smaller
candidate thresholds can be tested locally.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance

from .meshes import fetch_mesh_bbox_fast, get_view_mesh


POSITION_COLUMNS = (
    "ctr_pt_position_x",
    "ctr_pt_position_y",
    "ctr_pt_position_z",
)


def _regular_mesh(vertices: np.ndarray, faces: np.ndarray) -> pv.PolyData:
    """Construct PyVista PolyData from CloudVolume triangle mesh arrays."""
    return pv.PolyData.from_regular_faces(
        np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)
    )


def load_astrocyte_mesh(seg_vol: Any, cfg: Any):
    """Get (vertices_nm, faces) using the repo's versioned view-mesh cache."""
    fetch_mesh_bbox_fast(seg_vol, cfg, cfg.astro_id)
    cached = get_view_mesh(seg_vol, cfg, cfg.astro_id)
    if cached is None:
        raise RuntimeError(f"Could not fetch astrocyte mesh {cfg.astro_id}")
    vertices_nm, faces = cached
    if len(vertices_nm) == 0 or len(faces) == 0:
        raise RuntimeError(f"Astrocyte mesh {cfg.astro_id} is empty")
    print(f"Loaded astrocyte mesh with {len(vertices_nm):,} vertices")
    return np.asarray(vertices_nm, dtype=float), np.asarray(faces, dtype=np.int64)


def query_candidate_synapses(
    client: Any,
    cfg: Any,
    astro_vertices_vox: np.ndarray,
    voxel_resolution_nm: np.ndarray,
    contact_candidate_distance_nm: float,
    table_name: str = "synapses_pni_2",
) -> pd.DataFrame:
    """Query table in an expanded astrocyte bbox and vertex-distance filter it."""
    if contact_candidate_distance_nm <= 0:
        raise ValueError("contact_candidate_distance_nm must be positive")

    astro_vertices_nm = np.asarray(astro_vertices_vox, dtype=float) * np.asarray(
        voxel_resolution_nm, dtype=float
    )
    bbox_min_nm = astro_vertices_nm.min(axis=0) - contact_candidate_distance_nm
    bbox_max_nm = astro_vertices_nm.max(axis=0) + contact_candidate_distance_nm
    metadata = client.materialize.get_table_metadata(
        table_name, version=cfg.datastack_version
    )
    table_resolution_nm = np.asarray(metadata["voxel_resolution"], dtype=float)
    if table_resolution_nm.shape != (3,) or np.any(table_resolution_nm <= 0):
        raise ValueError(f"Invalid voxel_resolution in metadata: {table_resolution_nm}")
    bbox_table_units = np.stack(
        [bbox_min_nm / table_resolution_nm, bbox_max_nm / table_resolution_nm]
    )

    synapses = client.materialize.query_table(
        table_name,
        filter_spatial_dict={"ctr_pt_position": bbox_table_units.tolist()},
        split_positions=True,
        materialization_version=cfg.datastack_version,
        desired_resolution=[1, 1, 1],
    )
    missing = [column for column in POSITION_COLUMNS if column not in synapses]
    if missing:
        raise KeyError(
            f"Synapse query did not return split center-position columns: {missing}"
        )
    synapses = synapses.copy().reset_index(drop=True)
    if synapses.empty:
        return synapses

    positions_nm = synapses.loc[:, POSITION_COLUMNS].to_numpy(dtype=np.float64)
    valid = np.isfinite(positions_nm).all(axis=1)
    synapses = synapses.loc[valid].reset_index(drop=True)
    positions_nm = positions_nm[valid]
    if not len(synapses):
        return synapses

    tree = cKDTree(astro_vertices_nm)
    distances, _ = tree.query(
        positions_nm,
        distance_upper_bound=float(contact_candidate_distance_nm),
        workers=-1,
    )
    synapses["candidate_astro_vertex_distance_nm"] = distances
    return synapses.loc[np.isfinite(distances)].reset_index(drop=True)


def fetch_mesh_in_box(
    seg_vol: Any,
    root_id: Any,
    bbox_nm: np.ndarray,
    voxel_resolution_nm: np.ndarray,
    deduplicate_chunk_boundaries: bool = False,
):
    """Fetch one neuron mesh near a synapse.

    ``deduplicate_chunk_boundaries=False`` avoids CloudVolume's warning for
    variable layered Draco meshes, where boundary deduplication is unsupported.
    """
    try:
        root_id = int(root_id)
    except (TypeError, ValueError, OverflowError):
        return None
    if root_id == 0:
        return None

    bbox_vox_min = np.floor(bbox_nm[0] / voxel_resolution_nm).astype(np.int64)
    bbox_vox_max = np.ceil(bbox_nm[1] / voxel_resolution_nm).astype(np.int64)
    cloud_bbox = bbox_vox_min.tolist() + bbox_vox_max.tolist()
    try:
        mesh = seg_vol.mesh.get(
            root_id,
            bounding_box=cloud_bbox,
            fuse=True,
            deduplicate_chunk_boundaries=deduplicate_chunk_boundaries,
        )
        if isinstance(mesh, dict):
            mesh = mesh.get(root_id)
    except Exception as exc:
        print(f"Mesh fetch failed for root {root_id}: {type(exc).__name__}: {exc}")
        return None
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return None
    return (
        np.asarray(mesh.vertices, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.int32),
    )


class SurfaceDistanceQuery:
    """Reusable signed-distance query against one triangle surface."""

    def __init__(self, surface_vertices_nm: np.ndarray,
                 surface_faces: np.ndarray):
        surface = _regular_mesh(surface_vertices_nm, surface_faces)
        if surface.n_points == 0 or surface.n_cells == 0:
            raise ValueError("Distance surface must contain points and faces")
        self._surface = surface
        self._implicit_distance = vtkImplicitPolyDataDistance()
        self._implicit_distance.SetInput(surface)

    def distances(self, points_nm: np.ndarray) -> np.ndarray:
        """Return unsigned nearest-surface distances in nanometers."""
        points_nm = np.asarray(points_nm, dtype=float)
        if points_nm.size == 0:
            return np.empty(0, dtype=float)
        if points_nm.ndim != 2 or points_nm.shape[1] != 3:
            raise ValueError("points_nm must have shape (n_points, 3)")
        return np.fromiter(
            (abs(self._implicit_distance.EvaluateFunction(point))
             for point in points_nm),
            dtype=np.float64,
            count=len(points_nm),
        )


def vertex_to_surface_distances_nm(
    points_nm: np.ndarray,
    surface_vertices_nm: np.ndarray,
    surface_faces: np.ndarray,
) -> np.ndarray:
    """Convenience wrapper for a one-off point-to-surface distance query."""
    points_nm = np.asarray(points_nm, dtype=float)
    if not len(points_nm):
        return np.empty(0, dtype=float)
    return SurfaceDistanceQuery(surface_vertices_nm, surface_faces).distances(points_nm)


def _clean_id(value: Any) -> str:
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)) and float(value).is_integer():
        return str(int(value))
    return str(value).replace(os.sep, "_")


def _query_cache_path(output_dir: str, cfg: Any, table_name: str,
                      query_distance_nm: float) -> str:
    """Stable path for a broad synapse query result cache."""
    safe_table = "".join(c if c.isalnum() or c in "-_" else "_" for c in table_name)
    radius_tag = format(float(query_distance_nm), ".8g").replace(".", "p")
    return os.path.join(
        output_dir,
        "query_cache",
        f"astro{int(cfg.astro_id)}_{safe_table}_v{cfg.datastack_version}_"
        f"mip{cfg.mip}_r{radius_tag}nm.pkl",
    )


def _as_valid_root_id(value: Any) -> int | None:
    """Normalize a root ID for profiling and repetition counts."""
    try:
        root_id = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return root_id if root_id != 0 else None


def _restore_checkpoint(
    mesh_file: str,
    position_nm: np.ndarray,
    bbox_nm: np.ndarray,
    summary: dict[str, Any],
    row_index: int,
    synapse_id: str,
    synapse: pd.Series,
    vertex_rows: list[dict[str, Any]],
) -> bool:
    """Restore a completed synapse archive if its geometry matches this run."""
    try:
        with np.load(mesh_file, allow_pickle=False) as archive:
            if not np.array_equal(archive["synapse_position_nm"], position_nm):
                return False
            if not np.array_equal(archive["bbox_nm"], bbox_nm):
                return False

            restored_rows: list[dict[str, Any]] = []
            for side, root_col in (("pre", "pre_pt_root_id"), ("post", "post_pt_root_id")):
                vertices = np.asarray(archive[f"{side}_vertices_nm"])
                faces = np.asarray(archive[f"{side}_faces"])
                selected = np.asarray(archive[f"{side}_selected_vertex_indices"], dtype=np.int64)
                distances = np.asarray(archive[f"{side}_selected_distances_nm"], dtype=float)
                if selected.ndim != 1 or distances.ndim != 1 or len(selected) != len(distances):
                    return False
                if np.any(selected < 0) or np.any(selected >= len(vertices)):
                    return False
                if "{}_status".format(side) in archive:
                    status = str(np.asarray(archive[f"{side}_status"]).item())
                else:
                    # Older archives did not record status explicitly.
                    status = "ok" if len(vertices) and len(faces) else "mesh unavailable or empty"
                if status not in ("ok", "mesh unavailable or empty"):
                    return False
                summary[f"{side}_status"] = status
                if status == "ok":
                    summary[f"{side}_vertices_in_box"] = len(selected)
                for vertex_index, distance in zip(selected, distances):
                    vertex = vertices[vertex_index]
                    restored_rows.append({
                        "row_index": row_index,
                        "synapse_id": synapse_id,
                        "side": side,
                        "neuron_root_id": synapse.get(root_col, np.nan),
                        "mesh_vertex_index": int(vertex_index),
                        "x_nm": float(vertex[0]),
                        "y_nm": float(vertex[1]),
                        "z_nm": float(vertex[2]),
                        "astrocyte_surface_distance_nm": float(distance),
                    })
            vertex_rows.extend(restored_rows)
            return True
    except (OSError, ValueError, KeyError, EOFError):
        return False


def generate_candidate_dataframes(
    client: Any,
    seg_vol: Any,
    cfg: Any,
    output_dir: str,
    contact_candidate_distance_nm: float = 1500.0,
    radius_nm: float = 1125.0,
    max_synapses: int | None = 10,
    table_name: str = "synapses_pni_2",
    query_cache_distance_nm: float | None = None,
    use_query_cache: bool = True,
    mesh_fetch_workers: int = 2,
    deduplicate_chunk_boundaries: bool = False,
    resume_from_checkpoints: bool = True,
):
    """Generate and save candidate data for one astrocyte.

    Completed per-synapse NPZ archives are used as checkpoints by default.
    On rerun, archives matching the current synapse position and fetch box are
    loaded and their distance rows restored; incomplete or mismatched archives
    are recomputed. Final CSVs are rebuilt from both resumed and new results.
    """
    if cfg.astro_id is None:
        raise ValueError("Set cfg.astro_id to one astrocyte before running")
    if radius_nm <= 0 or contact_candidate_distance_nm <= 0:
        raise ValueError("radius_nm and contact_candidate_distance_nm must be positive")
    if mesh_fetch_workers < 1:
        raise ValueError("mesh_fetch_workers must be positive")
    if query_cache_distance_nm is None:
        query_cache_distance_nm = contact_candidate_distance_nm
    if query_cache_distance_nm < contact_candidate_distance_nm:
        raise ValueError(
            "query_cache_distance_nm must be >= contact_candidate_distance_nm; "
            "otherwise the cached query may omit candidates"
        )
    if max_synapses is not None and max_synapses < 1:
        raise ValueError("max_synapses must be None or a positive integer")

    os.makedirs(output_dir, exist_ok=True)
    mesh_cache_dir = os.path.join(output_dir, "local_meshes")
    os.makedirs(mesh_cache_dir, exist_ok=True)
    timings = {"query": 0.0, "mesh_fetch": 0.0, "mesh_select": 0.0,
               "distance": 0.0, "archive_write": 0.0, "csv_write": 0.0}
    fetch_profiles: dict[str, list[dict[str, Any]]] = {"pre": [], "post": []}

    astro_vertices_nm, astro_faces = load_astrocyte_mesh(seg_vol, cfg)
    distance_query = SurfaceDistanceQuery(astro_vertices_nm, astro_faces)
    _, _, astro_vertices_vox = fetch_mesh_bbox_fast(seg_vol, cfg, cfg.astro_id)
    voxel_resolution_nm = np.asarray(seg_vol.meta.resolution(cfg.mip), dtype=float)

    cache_path = _query_cache_path(output_dir, cfg, table_name, query_cache_distance_nm)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    query_started = time.perf_counter()
    if use_query_cache and os.path.exists(cache_path):
        try:
            broad_candidates = pd.read_pickle(cache_path)
            query_source = f"cache hit: {cache_path}"
        except Exception as exc:
            print(f"Warning: query cache unreadable ({exc}); querying CAVE again")
            broad_candidates = query_candidate_synapses(
                client, cfg, astro_vertices_vox, voxel_resolution_nm,
                query_cache_distance_nm, table_name,
            )
            broad_candidates.to_pickle(cache_path)
            query_source = "CAVE query (cache was unreadable)"
    else:
        broad_candidates = query_candidate_synapses(
            client, cfg, astro_vertices_vox, voxel_resolution_nm,
            query_cache_distance_nm, table_name,
        )
        if use_query_cache:
            broad_candidates.to_pickle(cache_path)
        query_source = "CAVE query"

    candidates = broad_candidates.loc[
        broad_candidates["candidate_astro_vertex_distance_nm"]
        <= contact_candidate_distance_nm
    ].reset_index(drop=True)
    timings["query"] = time.perf_counter() - query_started
    print(f"Candidate query source: {query_source}")
    print(f"Rows in broad query: {len(broad_candidates):,}; within "
          f"{contact_candidate_distance_nm:g} nm: {len(candidates):,}")
    if max_synapses is not None:
        candidates = candidates.iloc[:max_synapses].copy()

    total_candidates = len(candidates)
    summaries: list[dict[str, Any]] = []
    vertex_rows: list[dict[str, Any]] = []
    resumed_count = 0
    for row_index, (_, synapse) in enumerate(candidates.iterrows()):
        synapse_number = row_index + 1
        report_synapse = (
            synapse_number == 1
            or synapse_number % 25 == 0
            or synapse_number == total_candidates
        )
        position_nm = synapse.loc[list(POSITION_COLUMNS)].to_numpy(dtype=float)
        bbox_nm = np.stack([position_nm - radius_nm, position_nm + radius_nm])
        source_id = synapse.get("id", synapse.get("synapse_id", row_index))
        synapse_id = _clean_id(source_id)
        mesh_file = os.path.join(mesh_cache_dir, f"synapse_{row_index:06d}_{synapse_id}.npz")
        summary: dict[str, Any] = {
            "row_index": row_index,
            "synapse_id": synapse_id,
            "astrocyte_root_id": int(cfg.astro_id),
            "pre_pt_root_id": synapse.get("pre_pt_root_id", np.nan),
            "post_pt_root_id": synapse.get("post_pt_root_id", np.nan),
            "synapse_x_nm": position_nm[0],
            "synapse_y_nm": position_nm[1],
            "synapse_z_nm": position_nm[2],
            "candidate_astro_vertex_distance_nm": synapse[
                "candidate_astro_vertex_distance_nm"
            ],
            "radius_nm": float(radius_nm),
            "bbox_min_x_nm": bbox_nm[0, 0],
            "bbox_min_y_nm": bbox_nm[0, 1],
            "bbox_min_z_nm": bbox_nm[0, 2],
            "bbox_max_x_nm": bbox_nm[1, 0],
            "bbox_max_y_nm": bbox_nm[1, 1],
            "bbox_max_z_nm": bbox_nm[1, 2],
            "mesh_cache_file": os.path.relpath(mesh_file, output_dir),
            "pre_status": "not processed",
            "post_status": "not processed",
        }
        archive: dict[str, np.ndarray] = {
            "synapse_position_nm": position_nm.astype(np.float64),
            "bbox_nm": bbox_nm.astype(np.float64),
        }

        if resume_from_checkpoints and os.path.exists(mesh_file):
            if _restore_checkpoint(
                mesh_file, position_nm, bbox_nm, summary, row_index,
                synapse_id, synapse, vertex_rows,
            ):
                summaries.append(summary)
                resumed_count += 1
                if report_synapse:
                    print(f"[checkpoint] resumed [{synapse_number}/{total_candidates}] "
                          f"Synapse {synapse_id}")
                continue
            if report_synapse:
                print(f"[checkpoint] archive invalid or stale; refetching synapse {synapse_id}")

        side_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray] | None] = {}
        all_selected_vertices = []
        fetch_jobs = []
        for side, root_col in (("pre", "pre_pt_root_id"), ("post", "post_pt_root_id")):
            fetch_jobs.append((side, root_col, synapse.get(root_col)))

        pair_fetch_started = time.perf_counter()
        fetch_results: dict[str, tuple[Any, float, dict[str, Any]]] = {}
        if mesh_fetch_workers == 1:
            for side, root_col, raw_root_id in fetch_jobs:
                fetch_started = time.perf_counter()
                mesh_data = fetch_mesh_in_box(
                    seg_vol, raw_root_id, bbox_nm, voxel_resolution_nm,
                    deduplicate_chunk_boundaries=deduplicate_chunk_boundaries,
                )
                elapsed = time.perf_counter() - fetch_started
                profile = {
                    "root_id": _as_valid_root_id(raw_root_id),
                    "seconds": elapsed,
                    "synapse_id": synapse_id,
                    "vertices": int(len(mesh_data[0])) if mesh_data is not None else 0,
                    "faces": int(len(mesh_data[1])) if mesh_data is not None else 0,
                    "array_bytes": int(mesh_data[0].nbytes + mesh_data[1].nbytes)
                    if mesh_data is not None else 0,
                    "status": "ok" if mesh_data is not None else "unavailable_or_invalid",
                }
                fetch_results[side] = (mesh_data, elapsed, profile)
        else:
            def fetch_side(job):
                side, root_col, raw_root_id = job
                fetch_started = time.perf_counter()
                mesh_data = fetch_mesh_in_box(
                    seg_vol, raw_root_id, bbox_nm, voxel_resolution_nm,
                    deduplicate_chunk_boundaries=deduplicate_chunk_boundaries,
                )
                elapsed = time.perf_counter() - fetch_started
                profile = {
                    "root_id": _as_valid_root_id(raw_root_id),
                    "seconds": elapsed,
                    "synapse_id": synapse_id,
                    "vertices": int(len(mesh_data[0])) if mesh_data is not None else 0,
                    "faces": int(len(mesh_data[1])) if mesh_data is not None else 0,
                    "array_bytes": int(mesh_data[0].nbytes + mesh_data[1].nbytes)
                    if mesh_data is not None else 0,
                    "status": "ok" if mesh_data is not None else "unavailable_or_invalid",
                }
                return side, mesh_data, elapsed, profile

            with ThreadPoolExecutor(max_workers=mesh_fetch_workers) as executor:
                for side, mesh_data, elapsed, profile in executor.map(fetch_side, fetch_jobs):
                    fetch_results[side] = (mesh_data, elapsed, profile)

        pair_elapsed = time.perf_counter() - pair_fetch_started
        timings["mesh_fetch"] += pair_elapsed

        for side, root_col in (("pre", "pre_pt_root_id"), ("post", "post_pt_root_id")):
            mesh_data, fetch_elapsed, profile = fetch_results[side]
            fetch_profiles[side].append(profile)
            if report_synapse:
                print(
                    f"[mesh-fetch] synapse={synapse_id} side={side} root={profile['root_id']} "
                    f"bbox_nm={2 * radius_nm:g}^3 elapsed={fetch_elapsed:.3f}s "
                    f"status={profile['status']} vertices={profile['vertices']:,} "
                    f"faces={profile['faces']:,} arrays={profile['array_bytes']:,}B"
                )

            if mesh_data is None:
                side_data[side] = None
                summary[f"{side}_status"] = "mesh unavailable or empty"
                archive[f"{side}_vertices_nm"] = np.empty((0, 3), dtype=np.float32)
                archive[f"{side}_faces"] = np.empty((0, 3), dtype=np.int32)
                archive[f"{side}_selected_vertex_indices"] = np.empty(0, dtype=np.int64)
                archive[f"{side}_selected_distances_nm"] = np.empty(0, dtype=np.float32)
                archive[f"{side}_status"] = np.asarray("mesh unavailable or empty")
                continue

            mesh_vertices_nm, mesh_faces = mesh_data
            selection_started = time.perf_counter()
            inside = np.all((mesh_vertices_nm >= bbox_nm[0]) &
                            (mesh_vertices_nm <= bbox_nm[1]), axis=1)
            selected_indices = np.flatnonzero(inside)
            timings["mesh_select"] += time.perf_counter() - selection_started
            side_data[side] = (mesh_vertices_nm, mesh_faces, selected_indices)
            all_selected_vertices.append(mesh_vertices_nm[selected_indices])
            archive[f"{side}_vertices_nm"] = mesh_vertices_nm
            archive[f"{side}_faces"] = mesh_faces
            archive[f"{side}_selected_vertex_indices"] = selected_indices.astype(np.int64)
            archive[f"{side}_status"] = np.asarray("ok")

        if report_synapse:
            print(f"[mesh-fetch-pair] synapse={synapse_id} workers={mesh_fetch_workers} "
                  f"elapsed={pair_elapsed:.3f}s")

        distance_started = time.perf_counter()
        if all_selected_vertices:
            all_distances = distance_query.distances(
                np.concatenate(all_selected_vertices, axis=0)
            )
        else:
            all_distances = np.empty(0, dtype=float)
        timings["distance"] += time.perf_counter() - distance_started

        offset = 0
        for side, root_col in (("pre", "pre_pt_root_id"), ("post", "post_pt_root_id")):
            data = side_data[side]
            if data is None:
                continue
            mesh_vertices_nm, _, selected_indices = data
            selected_vertices = mesh_vertices_nm[selected_indices]
            count = len(selected_indices)
            distances_nm = all_distances[offset:offset + count]
            offset += count
            summary[f"{side}_status"] = "ok"
            summary[f"{side}_vertices_in_box"] = count
            archive[f"{side}_selected_distances_nm"] = distances_nm.astype(np.float32)
            for vertex_index, vertex_nm, distance_nm in zip(
                selected_indices, selected_vertices, distances_nm
            ):
                vertex_rows.append({
                    "row_index": row_index,
                    "synapse_id": synapse_id,
                    "side": side,
                    "neuron_root_id": synapse.get(root_col, np.nan),
                    "mesh_vertex_index": int(vertex_index),
                    "x_nm": float(vertex_nm[0]),
                    "y_nm": float(vertex_nm[1]),
                    "z_nm": float(vertex_nm[2]),
                    "astrocyte_surface_distance_nm": float(distance_nm),
                })

        archive_started = time.perf_counter()
        np.savez_compressed(mesh_file, **archive)
        timings["archive_write"] += time.perf_counter() - archive_started
        summaries.append(summary)
        if report_synapse:
            print(f"[{synapse_number}/{total_candidates}] Synapse {synapse_id}: "
                  f"pre={summary['pre_status']}, post={summary['post_status']}")

    print(f"Checkpoint resume: restored {resumed_count:,}/{total_candidates:,} synapses")
    for side, profiles in fetch_profiles.items():
        durations = np.asarray([item["seconds"] for item in profiles], dtype=float)
        valid_roots = [item["root_id"] for item in profiles if item["root_id"] is not None]
        root_counts = Counter(valid_roots)
        repeated = {root: count for root, count in root_counts.items() if count > 1}
        successful = [item for item in profiles if item["status"] == "ok"]
        total_bytes = sum(item["array_bytes"] for item in profiles)
        if len(durations):
            print(
                f"[mesh-fetch-summary] workers={mesh_fetch_workers} side={side} "
                f"requests={len(profiles)} ok={len(successful)} time={durations.sum():.2f}s "
                f"median={np.median(durations):.3f}s max={durations.max():.3f}s "
                f"vertices={sum(item['vertices'] for item in profiles):,} "
                f"faces={sum(item['faces'] for item in profiles):,} "
                f"arrays={total_bytes:,}B unique_roots={len(root_counts)} "
                f"repeated_roots={repeated}"
            )

    summary_df = pd.DataFrame(summaries)
    vertices_df = pd.DataFrame(vertex_rows, columns=[
        "row_index", "synapse_id", "side", "neuron_root_id",
        "mesh_vertex_index", "x_nm", "y_nm", "z_nm",
        "astrocyte_surface_distance_nm",
    ])
    summary_path = os.path.join(output_dir, "synapse_summary.csv")
    vertices_path = os.path.join(output_dir, "synapse_vertices.csv")
    csv_started = time.perf_counter()
    summary_df.to_csv(summary_path, index=False)
    vertices_df.to_csv(vertices_path, index=False)
    timings["csv_write"] = time.perf_counter() - csv_started
    print(f"Saved {len(summary_df):,} synapses to {summary_path}")
    print(f"Saved {len(vertices_df):,} vertex distances to {vertices_path}")
    print("Stage timings (seconds): " + ", ".join(
        f"{stage}={elapsed:.2f}" for stage, elapsed in timings.items()
    ))
    return summary_df, vertices_df


def load_astrocyte_mesh_for_visualization(seg_vol: Any, cfg: Any):
    """Public wrapper used by the example visualizer."""
    return load_astrocyte_mesh(seg_vol, cfg)


def pyvista_mesh(vertices_nm: np.ndarray, faces: np.ndarray) -> pv.PolyData:
    """Public helper for creating a display mesh from saved arrays."""
    return _regular_mesh(vertices_nm, faces)

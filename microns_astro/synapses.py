"""Candidate-synapse extraction and neuron-to-astrocyte mesh distances.

This module intentionally separates candidate selection from the later
contacted/not-contacted threshold rule. Candidate selection currently uses
nearest astrocyte *mesh vertex* distance as a broad-phase filter; saved
per-neuron-vertex distances are measured to the astrocyte mesh surface.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree
from vtkmodules.vtkCommonDataModel import vtkImplicitPolyDataDistance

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
    # This first checks the target-mesh cache (voxel vertices) and fetches it
    # only if absent. Those vertices support the inexpensive candidate filter.
    _, _, _ = fetch_mesh_bbox_fast(seg_vol, cfg, cfg.astro_id)

    # The view-mesh helper also checks its cache, but includes faces required
    # for surface distances and the visualization.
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
    """Query around the astrocyte and keep rows near its mesh vertices.

    The materialization spatial filter is given in the table's voxel units;
    returned synapse center positions are requested in nanometers.
    """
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
    synapses = synapses.loc[np.isfinite(distances)].reset_index(drop=True)
    return synapses


def fetch_mesh_in_box(seg_vol: Any, root_id: Any, bbox_nm: np.ndarray,
                      voxel_resolution_nm: np.ndarray):
    """Fetch one neuron mesh near a synapse; return vertices_nm, faces or None."""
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
        mesh = seg_vol.mesh.get(root_id, bounding_box=cloud_bbox, fuse=True)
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
    """Reusable signed-distance query against one triangle surface.

    VTK's implicit-distance object builds its locator when the surface is set.
    Keeping this object alive lets all subsequent query batches reuse that
    prepared surface rather than paying the setup cost for each pre/post mesh.
    The evaluation still uses the same VTK implicit-polydata distance as
    ``PolyData.compute_implicit_distance``.
    """

    def __init__(self, surface_vertices_nm: np.ndarray,
                 surface_faces: np.ndarray):
        surface = _regular_mesh(surface_vertices_nm, surface_faces)
        if surface.n_points == 0 or surface.n_cells == 0:
            raise ValueError("Distance surface must contain points and faces")
        self._surface = surface  # Keep the VTK input alive with its evaluator.
        self._implicit_distance = vtkImplicitPolyDataDistance()
        self._implicit_distance.SetInput(surface)

    def distances(self, points_nm: np.ndarray) -> np.ndarray:
        """Return unsigned nearest-surface distances in nanometers."""
        points_nm = np.asarray(points_nm, dtype=float)
        if points_nm.size == 0:
            return np.empty(0, dtype=float)
        if points_nm.ndim != 2 or points_nm.shape[1] != 3:
            raise ValueError("points_nm must have shape (n_points, 3)")
        # EvaluateFunction uses the already initialized VTK surface locator.
        # np.fromiter avoids an intermediate Python list of scalar objects.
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
    """Return unsigned point-to-triangle-surface distances in nanometers.

    Convenience wrapper for one-off use. For repeated queries against the same
    surface, construct ``SurfaceDistanceQuery`` once and reuse ``distances``.
    """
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


def generate_candidate_dataframes(
    client: Any,
    seg_vol: Any,
    cfg: Any,
    output_dir: str,
    contact_candidate_distance_nm: float = 1500.0,
    radius_nm: float = 1125.0,
    max_synapses: int | None = 10,
    table_name: str = "synapses_pni_2",
):
    """Generate and save summary and per-vertex CSV data for one astrocyte.

    Returns ``(summary_df, vertices_df)``. ``max_synapses=None`` processes all
    candidates; a positive integer is useful for an initial test run.
    """
    if cfg.astro_id is None:
        raise ValueError("Set cfg.astro_id to one astrocyte before running")
    if radius_nm <= 0:
        raise ValueError("radius_nm must be positive")
    if max_synapses is not None and max_synapses < 1:
        raise ValueError("max_synapses must be None or a positive integer")

    os.makedirs(output_dir, exist_ok=True)
    mesh_cache_dir = os.path.join(output_dir, "local_meshes")
    os.makedirs(mesh_cache_dir, exist_ok=True)

    astro_vertices_nm, astro_faces = load_astrocyte_mesh(seg_vol, cfg)
    # Build the expensive VTK surface locator once and reuse it for every
    # synapse and both neuron sides in this generator run.
    distance_query = SurfaceDistanceQuery(astro_vertices_nm, astro_faces)
    mins_vox, maxs_vox, astro_vertices_vox = fetch_mesh_bbox_fast(
        seg_vol, cfg, cfg.astro_id
    )
    del mins_vox, maxs_vox
    voxel_resolution_nm = np.asarray(seg_vol.meta.resolution(cfg.mip), dtype=float)

    candidates = query_candidate_synapses(
        client, cfg, astro_vertices_vox, voxel_resolution_nm,
        contact_candidate_distance_nm, table_name,
    )
    print(f"Candidate synapses after astrocyte-vertex prefilter: {len(candidates):,}")
    if max_synapses is not None:
        candidates = candidates.iloc[:max_synapses].copy()

    summaries: list[dict[str, Any]] = []
    vertex_rows: list[dict[str, Any]] = []
    for row_index, (_, synapse) in enumerate(candidates.iterrows()):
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

        for side, root_col in (("pre", "pre_pt_root_id"), ("post", "post_pt_root_id")):
            mesh_data = fetch_mesh_in_box(
                seg_vol, synapse.get(root_col), bbox_nm, voxel_resolution_nm
            )
            if mesh_data is None:
                summary[f"{side}_status"] = "mesh unavailable or empty"
                archive[f"{side}_vertices_nm"] = np.empty((0, 3), dtype=np.float32)
                archive[f"{side}_faces"] = np.empty((0, 3), dtype=np.int32)
                archive[f"{side}_selected_vertex_indices"] = np.empty(0, dtype=np.int64)
                archive[f"{side}_selected_distances_nm"] = np.empty(0, dtype=np.float32)
                continue

            mesh_vertices_nm, mesh_faces = mesh_data
            inside = np.all((mesh_vertices_nm >= bbox_nm[0]) &
                            (mesh_vertices_nm <= bbox_nm[1]), axis=1)
            selected_indices = np.flatnonzero(inside)
            selected_vertices = mesh_vertices_nm[selected_indices]
            distances_nm = distance_query.distances(selected_vertices)
            summary[f"{side}_status"] = "ok"
            summary[f"{side}_vertices_in_box"] = int(len(selected_indices))
            archive[f"{side}_vertices_nm"] = mesh_vertices_nm
            archive[f"{side}_faces"] = mesh_faces
            archive[f"{side}_selected_vertex_indices"] = selected_indices.astype(np.int64)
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

        np.savez_compressed(mesh_file, **archive)
        summaries.append(summary)
        print(f"[{row_index + 1}/{len(candidates)}] Synapse {synapse_id}: "
              f"pre={summary['pre_status']}, post={summary['post_status']}")

    summary_df = pd.DataFrame(summaries)
    vertices_df = pd.DataFrame(vertex_rows, columns=[
        "row_index", "synapse_id", "side", "neuron_root_id",
        "mesh_vertex_index", "x_nm", "y_nm", "z_nm",
        "astrocyte_surface_distance_nm",
    ])
    summary_path = os.path.join(output_dir, "synapse_summary.csv")
    vertices_path = os.path.join(output_dir, "synapse_vertices.csv")
    summary_df.to_csv(summary_path, index=False)
    vertices_df.to_csv(vertices_path, index=False)
    print(f"Saved {len(summary_df):,} synapses to {summary_path}")
    print(f"Saved {len(vertices_df):,} vertex distances to {vertices_path}")
    return summary_df, vertices_df


def load_astrocyte_mesh_for_visualization(seg_vol: Any, cfg: Any):
    """Public wrapper used by the example visualizer."""
    return load_astrocyte_mesh(seg_vol, cfg)


def pyvista_mesh(vertices_nm: np.ndarray, faces: np.ndarray) -> pv.PolyData:
    """Public helper for creating a display mesh from saved arrays."""
    return _regular_mesh(vertices_nm, faces)

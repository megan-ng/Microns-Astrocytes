#!/usr/bin/env python3
"""Visualize one generated candidate synapse and nearby neuron meshes.

The selected neuron vertices are shown as distance-colored points over the
pre/post meshes. Change SYNAPSE_INDEX to select a row from synapse_summary.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv

from microns_astro.cave import load_vol, setup_caveclient
from microns_astro.config import Config
from microns_astro.synapses import (
    load_astrocyte_mesh_for_visualization,
    pyvista_mesh,
)

# --- Change this to choose a row in synapse_summary.csv.
SYNAPSE_INDEX = 0


def main():
    cfg = Config()
    if cfg.astro_id is None:
        raise ValueError("Set astro_id in Config before running this example")
    data_dir = Path(cfg.out_dir(cfg.astro_id)) / "synapse_candidates"
    summary_path = data_dir / "synapse_summary.csv"
    vertices_path = data_dir / "synapse_vertices.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Run generate_synapse_candidates.py first: {summary_path}")

    summary_df = pd.read_csv(summary_path)
    if SYNAPSE_INDEX < 0 or SYNAPSE_INDEX >= len(summary_df):
        raise IndexError(
            f"SYNAPSE_INDEX={SYNAPSE_INDEX} is outside 0..{len(summary_df) - 1}"
        )
    row = summary_df.iloc[SYNAPSE_INDEX]
    vertices_df = pd.read_csv(vertices_path)
    selected_rows = vertices_df.loc[vertices_df["row_index"] == row["row_index"]]

    client = setup_caveclient(cfg.datastack_name, cfg.datastack_version)
    seg_vol = load_vol(client.info.segmentation_source(), cfg.mip)
    astro_vertices_nm, astro_faces = load_astrocyte_mesh_for_visualization(seg_vol, cfg)

    archive_path = data_dir / row["mesh_cache_file"]
    with np.load(archive_path) as data:
        bbox_nm = data["bbox_nm"]
        synapse_position_nm = data["synapse_position_nm"]
        pre_vertices_nm = data["pre_vertices_nm"]
        pre_faces = data["pre_faces"]
        pre_indices = data["pre_selected_vertex_indices"]
        pre_distances = data["pre_selected_distances_nm"]
        post_vertices_nm = data["post_vertices_nm"]
        post_faces = data["post_faces"]
        post_indices = data["post_selected_vertex_indices"]
        post_distances = data["post_selected_distances_nm"]

    plotter = pv.Plotter()
    astro_mesh = pyvista_mesh(astro_vertices_nm, astro_faces)
    try:
        astro_local = astro_mesh.clip_box(bounds=bbox_nm.reshape(-1).tolist(), invert=False)
    except Exception:
        # Full astrocyte rendering is a useful fallback across PyVista versions.
        astro_local = astro_mesh
    if astro_local.n_points:
        plotter.add_mesh(astro_local, color="green", opacity=0.22, label="Astrocyte")

    for side, vertices_nm, faces, indices, distances, color, label in (
        ("pre", pre_vertices_nm, pre_faces, pre_indices, pre_distances, "royalblue", "Pre-neuron"),
        ("post", post_vertices_nm, post_faces, post_indices, post_distances, "tomato", "Post-neuron"),
    ):
        if len(vertices_nm) and len(faces):
            neuron_mesh = pyvista_mesh(vertices_nm, faces)
            plotter.add_mesh(neuron_mesh, color=color, opacity=0.2, label=label)
        if len(indices):
            points = vertices_nm[indices]
            colored = pv.PolyData(points)
            colored["astrocyte_surface_distance_nm"] = distances
            plotter.add_mesh(
                colored,
                scalars="astrocyte_surface_distance_nm",
                cmap="magma_r",
                point_size=8,
                render_points_as_spheres=True,
                scalar_bar_args={"title": "Distance to astrocyte (nm)"},
                label=f"{label} vertex distances",
            )

    box_bounds = [
        bbox_nm[0, 0], bbox_nm[1, 0],
        bbox_nm[0, 1], bbox_nm[1, 1],
        bbox_nm[0, 2], bbox_nm[1, 2],
    ]
    plotter.add_mesh(pv.Box(bounds=box_bounds), style="wireframe", color="black",
                     line_width=2, label="Synapse bounding box")
    plotter.add_mesh(pv.Sphere(radius=100, center=synapse_position_nm),
                     color="yellow", label="Synapse centre")
    plotter.add_text(
        f"Synapse {row['synapse_id']} (summary row {SYNAPSE_INDEX})\n"
        f"Candidate vertex distance: {row['candidate_astro_vertex_distance_nm']:.1f} nm",
        position="upper_left", font_size=10, color="black",
    )
    plotter.add_legend()
    plotter.add_axes()
    plotter.show()


if __name__ == "__main__":
    main()

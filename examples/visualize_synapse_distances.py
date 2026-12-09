#!/usr/bin/env python3
"""Visualize one generated candidate synapse and nearby neuron meshes.

The plot includes independent checkbox controls for the astrocyte, pre- and
post-neuron meshes, distance-colored neuron vertices, the synapse bounding box,
and synapse center. Change SYNAPSE_INDEX to select a summary CSV row.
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


def add_visibility_checkbox(plotter, actor, label, y_position, checked=True):
    """Add a labeled checkbox that controls one plotted actor's visibility."""
    plotter.add_checkbox_button_widget(
        lambda value: actor.SetVisibility(bool(value)),
        value=checked,
        position=(10, y_position),
        size=24,
        border_size=2,
        color_on="green",
        color_off="white",
        background_color="gray",
    )
    # Checkbox widgets have no text label, so place a matching label beside it.
    plotter.add_text(
        label,
        position=(42, y_position + 5),
        font_size=10,
        color="black",
    )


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

    # PyVista expects [xmin, xmax, ymin, ymax, zmin, zmax].
    box_bounds = [
        bbox_nm[0, 0], bbox_nm[1, 0],
        bbox_nm[0, 1], bbox_nm[1, 1],
        bbox_nm[0, 2], bbox_nm[1, 2],
    ]

    plotter = pv.Plotter()
    control_actors = []

    astro_mesh = pyvista_mesh(astro_vertices_nm, astro_faces)
    astro_local = astro_mesh.clip_box(bounds=box_bounds, invert=False)
    if astro_local.n_points == 0:
        print("Warning: astrocyte mesh has no points inside this synapse box; "
              "showing the full astrocyte mesh instead.")
        astro_local = astro_mesh
    astro_actor = plotter.add_mesh(
        astro_local, color="green", opacity=0.35, label="Astrocyte"
    )
    control_actors.append((astro_actor, "Astrocyte mesh"))

    for side, vertices_nm, faces, indices, distances, color, label in (
        ("pre", pre_vertices_nm, pre_faces, pre_indices, pre_distances,
         "royalblue", "Pre-neuron"),
        ("post", post_vertices_nm, post_faces, post_indices, post_distances,
         "tomato", "Post-neuron"),
    ):
        if len(vertices_nm) and len(faces):
            neuron_mesh = pyvista_mesh(vertices_nm, faces)
            actor = plotter.add_mesh(neuron_mesh, color=color, opacity=0.2, label=label)
            control_actors.append((actor, f"{label} mesh"))

        if len(indices):
            points = vertices_nm[indices]
            colored = pv.PolyData(points)
            colored["astrocyte_surface_distance_nm"] = distances
            actor = plotter.add_mesh(
                colored,
                scalars="astrocyte_surface_distance_nm",
                cmap="magma_r",
                point_size=8,
                render_points_as_spheres=True,
                scalar_bar_args={"title": "Distance to astrocyte (nm)"},
                label=f"{label} vertex distances",
            )
            control_actors.append((actor, f"{label} distance points"))

    box_actor = plotter.add_mesh(
        pv.Box(bounds=box_bounds), style="wireframe", color="black",
        line_width=2, label="Synapse bounding box",
    )
    control_actors.append((box_actor, "Synapse bounding box"))

    center_actor = plotter.add_mesh(
        pv.Sphere(radius=100, center=synapse_position_nm),
        color="yellow", label="Synapse centre",
    )
    control_actors.append((center_actor, "Synapse centre"))

    plotter.add_text(
        f"Synapse {row['synapse_id']} (summary row {SYNAPSE_INDEX})\n"
        f"Candidate vertex distance: {row['candidate_astro_vertex_distance_nm']:.1f} nm",
        position="upper_left", font_size=10, color="black",
    )

    # Stack controls vertically along the lower-left side of the render window.
    for index, (actor, label) in enumerate(control_actors):
        add_visibility_checkbox(
            plotter, actor, label, y_position=12 + index * 34
        )

    plotter.add_legend()
    plotter.add_axes()
    plotter.show()


if __name__ == "__main__":
    main()

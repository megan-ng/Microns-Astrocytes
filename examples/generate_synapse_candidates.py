#!/usr/bin/env python3
"""Generate candidate synapse and neuron-vertex distance data for one astrocyte.

Run from the repository root after installing the ``pipeline`` and ``mesh``
extras and configuring CAVEclient credentials.
"""

from pathlib import Path

from microns_astro.cave import load_vol, setup_caveclient
from microns_astro.config import Config
from microns_astro.synapses import generate_candidate_dataframes

# --- Change these for test runs / analysis.
CONTACT_CANDIDATE_DISTANCE_NM = 1500.0
# Keep this at the broadest radius you plan to compare. The first run queries
# CAVE and caches rows; smaller candidate distances then filter that cache.
QUERY_CACHE_DISTANCE_NM = 1500.0
RADIUS_NM = CONTACT_CANDIDATE_DISTANCE_NM * 0.75
MAX_SYNAPSES = 10  # Set to None to process all candidates.
SYNAPSE_TABLE = "synapses_pni_2"
USE_QUERY_CACHE = True


def main():
    cfg = Config()
    if cfg.astro_id is None:
        raise ValueError("Set astro_id in Config before running this example")

    client = setup_caveclient(cfg.datastack_name, cfg.datastack_version)
    seg_vol = load_vol(client.info.segmentation_source(), cfg.mip)
    output_dir = Path(cfg.out_dir(cfg.astro_id)) / "synapse_candidates"

    generate_candidate_dataframes(
        client=client,
        seg_vol=seg_vol,
        cfg=cfg,
        output_dir=str(output_dir),
        contact_candidate_distance_nm=CONTACT_CANDIDATE_DISTANCE_NM,
        query_cache_distance_nm=QUERY_CACHE_DISTANCE_NM,
        use_query_cache=USE_QUERY_CACHE,
        radius_nm=RADIUS_NM,
        max_synapses=MAX_SYNAPSES,
        table_name=SYNAPSE_TABLE,
    )


if __name__ == "__main__":
    main()

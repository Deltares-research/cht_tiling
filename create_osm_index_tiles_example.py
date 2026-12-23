"""Create OSM-masked SFINCS index tiles for offline model preparation."""

import argparse
import logging
from pathlib import Path

import xugrid as xu

from cht_tiling.index_tiles import make_index_tiles_quadtree, make_osm_mask_tiles


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create OSM-masked SFINCS index tiles."
    )
    parser.add_argument("--grid-file", type=Path, required=True)
    parser.add_argument("--osm-geometry", type=Path, required=True)
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Model directory containing the tiling/ and tiling_osm/ folders.",
    )
    parser.add_argument(
        "--zoom-range",
        type=int,
        nargs=2,
        required=True,
        metavar=("MIN", "MAX"),
        help="Inclusive zoom range for both mask and index tiles.",
    )
    args = parser.parse_args()

    min_zoom, max_zoom = args.zoom_range
    if min_zoom < 0 or max_zoom < min_zoom:
        parser.error("--zoom-range must satisfy 0 <= MIN <= MAX")

    logging.basicConfig(
        level=logging.INFO,
        format="%(name)s - %(levelname)s - %(message)s",
    )

    mask_folder = args.model_path / "tiling_osm" / "osm_mask"
    index_folder = args.model_path / "tiling" / "indices"

    grid = xu.open_dataset(str(args.grid_file))
    try:
        make_osm_mask_tiles(
            grid=grid,
            output_folder=str(mask_folder),
            osm_geometry_path=str(args.osm_geometry),
            zoom_range=[min_zoom, max_zoom],
        )
        make_index_tiles_quadtree(
            grid=grid,
            path=str(index_folder),
            zoom_range=[min_zoom, max_zoom],
            topo_path=None,
            osm_mask_path=str(mask_folder),
        )
    finally:
        grid.close()


if __name__ == "__main__":
    main()

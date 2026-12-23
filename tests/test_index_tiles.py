from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from cht_tiling.index_tiles import (
    make_index_tiles_quadtree,
    make_osm_mask_tiles,
)
from cht_tiling.utils import png2int


class _GridVariable:
    def __init__(self, values):
        self._values = np.asarray(values)

    def __len__(self):
        return len(self._values)

    def to_numpy(self):
        return self._values


class _GridCRS:
    def to_numpy(self):
        return "EPSG:3857"


class _Grid:
    attrs = {
        "x0": -10_000.0,
        "y0": -10_000.0,
        "dx": 1_000.0,
        "dy": 1_000.0,
        "nmax": 2,
        "mmax": 2,
        "rotation": 0.0,
        "nr_levels": 1,
    }
    grid = SimpleNamespace(bounds=(-10_000.0, -10_000.0, 10_000.0, 10_000.0))
    crs = _GridCRS()
    _variables = {
        "level": _GridVariable([1]),
        "n": _GridVariable([1]),
        "m": _GridVariable([1]),
    }

    def __getitem__(self, key):
        return self._variables[key]


def test_make_osm_mask_tiles_masks_supplied_polygons(tmp_path):
    osm_path = tmp_path / "land.gpkg"
    gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[box(-1_000, -1_000, 1_000, 1_000)],
        crs="EPSG:3857",
    ).to_file(osm_path)

    output_folder = tmp_path / "osm_mask"
    make_osm_mask_tiles(
        grid=_Grid(),
        output_folder=str(output_folder),
        osm_geometry_path=str(osm_path),
        zoom_range=[10, 10],
    )

    tiles = list(output_folder.glob("10/*/*.png"))
    assert tiles
    mask = png2int(str(tiles[0]), -999)
    assert np.any(mask == 0)
    assert np.any(mask == 1)


def test_make_index_tiles_requires_every_requested_osm_mask_tile(tmp_path):
    with pytest.raises(FileNotFoundError, match="OSM mask tile not found"):
        make_index_tiles_quadtree(
            grid=_Grid(),
            path=str(tmp_path / "indices"),
            zoom_range=[0, 0],
            topo_path=None,
            osm_mask_path=str(tmp_path / "missing_masks"),
        )

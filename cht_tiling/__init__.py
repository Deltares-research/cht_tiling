"""CHT Tiling package for generating and managing slippy map tile sets."""

__version__ = "0.1.2"

from cht_tiling.flood_map import FloodMap as FloodMap
from cht_tiling.flood_map import (
    apply_structures_to_index_cog as apply_structures_to_index_cog,
)
from cht_tiling.index_tiles import make_osm_mask_tiles
from cht_tiling.tiled_web_map import TiledWebMap as TiledWebMap
from cht_tiling.topobathy_map import TopoBathyMap as TopoBathyMap

__all__ = [
    "TiledWebMap",
    "FloodMap",
    "TopoBathyMap",
    "apply_structures_to_index_cog",
    "make_osm_mask_tiles",
]

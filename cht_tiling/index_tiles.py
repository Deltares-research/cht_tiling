"""Generate slippy-map index tiles that map each pixel to a grid cell index."""

from __future__ import annotations

import logging
import math
import os
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import Polygon as ShapelyPolygon

from cht_tiling.utils import (
    binary_search,
    deg2num,
    int2png,
    png2int,
    makedir,
    num2deg,
    png2elevation,
)

logger = logging.getLogger(__name__)


def make_index_tiles(
    twm: Any,
    topo_path: str | None = None,
    osm_mask_path: str | None = None,
) -> None:
    """Create index tiles for a TiledWebMap grid, dispatching by grid type.

    Currently only QuadTree grids (identified by a ``"level"`` data array) are
    supported.

    **Typical workflow**: Generate OSM boolean mask tiles with
    make_osm_mask_tiles(), then pass their folder as ``osm_mask_path`` here so
    this function can apply the mask to the generated model-cell index tiles.

    Parameters
    ----------
    twm : Any
        TiledWebMap instance with ``data``, ``path``, and ``zoom_range`` attributes.
    topo_path : str | None
        Optional path to pre-existing topography tiles used for masking (legacy).
        Pixels where elevation > 0 are masked out as land. Not recommended for
        flat terrain like the Netherlands; use make_osm_mask_tiles() instead.
    osm_mask_path : str | None
        Optional path to OpenStreetMap-based boolean mask tiles where 0 = land (invalid),
        1 = water (valid).

    Raises
    ------
    ValueError
        If the grid type cannot be determined.
    """
    if not twm.zoom_range:
        twm.zoom_range = [0, 13]

    if "level" in twm.data:
        make_index_tiles_quadtree(
            twm.data, twm.path, twm.zoom_range, topo_path, osm_mask_path
        )
    else:
        raise ValueError("Grid type not recognized by make_index_tiles")


def make_index_tiles_quadtree(
    grid: Any,
    path: str,
    zoom_range: list[int],
    topo_path: str | None,
    osm_mask_path: str | None = None,
) -> None:
    """Generate index tiles for a QuadTree grid at each zoom level.

    For every tile in the zoom range that overlaps the grid extent, each pixel is
    mapped to the index of the finest-level grid cell that contains it. The result
    is written as a 32-bit integer PNG tile.

    OSM boolean mask tiles are applied to the generated model-cell index tiles.

    Parameters
    ----------
    grid : Any
        xarray-like grid dataset with attributes ``x0``, ``y0``, ``dx``, ``dy``,
        ``nmax``, ``mmax``, ``rotation``, ``nr_levels`` and data variables
        ``level``, ``n``, ``m``.
    path : str
        Output directory for the index tile pyramid.
    zoom_range : list[int]
        Two-element list ``[min_zoom, max_zoom]``.
    topo_path : str | None
        Optional path to topography tiles; pixels where elevation > 0 are masked out (legacy).
        Not recommended for flat terrain. Use make_osm_mask_tiles() instead.
    osm_mask_path : str | None
        Optional path to OpenStreetMap-based boolean mask tiles. Masked cells in
        these tiles are excluded from the generated index tiles.
    """
    npix = 256

    if topo_path is not None and osm_mask_path is not None:
        raise ValueError("Provide either topo_path or osm_mask_path, not both")

    x0 = grid.attrs["x0"]
    y0 = grid.attrs["y0"]
    dx = grid.attrs["dx"]
    dy = grid.attrs["dy"]
    nmax = grid.attrs["nmax"]
    mmax = grid.attrs["mmax"]
    rotation = grid.attrs["rotation"]
    nr_refinement_levels = grid.attrs["nr_levels"]

    nr_cells = len(grid["level"])

    cosrot = math.cos(-rotation * math.pi / 180)
    sinrot = math.sin(-rotation * math.pi / 180)

    ifirst = np.zeros(nr_refinement_levels, dtype=int)
    for ilev in range(0, nr_refinement_levels):
        ifirst[ilev] = np.where(grid["level"].to_numpy()[:] == ilev + 1)[0][0]

    bnds = grid.grid.bounds

    xmin = bnds[0] - 2 * dx
    xmax = bnds[2] + 2 * dx
    ymin = bnds[1] - 2 * dy
    ymax = bnds[3] + 2 * dy

    crs = grid.crs.to_numpy()

    transformer = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
    lon_min, lat_min = transformer.transform(xmin, ymin)
    lon_max, lat_max = transformer.transform(xmax, ymax)
    lon_range = [lon_min, lon_max]
    lat_range = [lat_min, lat_max]

    transformer_a = Transformer.from_crs(
        CRS.from_epsg(4326), CRS.from_epsg(3857), always_xy=True
    )
    transformer_b = Transformer.from_crs(CRS.from_epsg(3857), crs, always_xy=True)

    i0_lev: list[int] = []
    i1_lev: list[int] = []
    nmax_lev: list[int] = []
    mmax_lev: list[int] = []
    nm_lev: list[np.ndarray] = []
    for level in range(nr_refinement_levels):
        i0 = ifirst[level]
        if level < nr_refinement_levels - 1:
            i1 = ifirst[level + 1]
        else:
            i1 = nr_cells
        i0_lev.append(i0)
        i1_lev.append(i1)
        nmax_lev.append(np.amax(grid["n"].to_numpy()[i0:i1]) + 1)
        mmax_lev.append(np.amax(grid["m"].to_numpy()[i0:i1]) + 1)
        nn = grid["n"].to_numpy()[i0:i1] - 1
        mm = grid["m"].to_numpy()[i0:i1] - 1
        nm_lev.append(mm * nmax_lev[level] + nn)

    for izoom in range(zoom_range[0], zoom_range[1] + 1):
        logger.info(f"Processing zoom level {izoom}")

        zoom_path = os.path.join(path, str(izoom))

        dxy = (40075016.686 / npix) / 2**izoom
        xx = np.linspace(0.0, (npix - 1) * dxy, num=npix)
        yy = xx[:]
        xv, yv = np.meshgrid(xx, yy)

        ix0, iy0 = deg2num(lat_range[1], lon_range[0], izoom)
        ix1, iy1 = deg2num(lat_range[0], lon_range[1], izoom)

        for i in range(ix0, ix1 + 1):
            path_okay = False
            zoom_path_i = os.path.join(zoom_path, str(i))

            for j in range(iy0, iy1 + 1):
                file_name = os.path.join(zoom_path_i, f"{j}.png")

                zbtile = None
                osm_tile = None

                if osm_mask_path is not None:
                    file_name_osm = os.path.join(
                        osm_mask_path, str(izoom), str(i), f"{j}.png"
                    )
                    if not os.path.isfile(file_name_osm):
                        raise FileNotFoundError(
                            f"OSM mask tile not found: {file_name_osm}"
                        )
                    osm_tile = png2int(file_name_osm, -999)
                elif topo_path is not None:
                    file_name_topo = os.path.join(
                        topo_path, str(izoom), str(i), f"{j}.png"
                    )
                    if os.path.exists(file_name_topo):
                        zbtile = png2elevation(file_name_topo)

                lat, lon = num2deg(i, j, izoom)

                xo, yo = transformer_a.transform(lon, lat)

                x = xo + xv[:] + 0.5 * dxy
                y = yo - yv[:] - 0.5 * dxy

                x, y = transformer_b.transform(x, y)

                x00 = x - x0
                y00 = y - y0
                xg = x00 * cosrot - y00 * sinrot
                yg = x00 * sinrot + y00 * cosrot

                indx = np.full((npix, npix), -999, dtype=int)

                for ilev in range(nr_refinement_levels):
                    nmax = nmax_lev[ilev]
                    mmax = mmax_lev[ilev]
                    i0 = i0_lev[ilev]
                    i1 = i1_lev[ilev]
                    dxr = dx / 2**ilev
                    dyr = dy / 2**ilev
                    iind = np.floor(xg / dxr).astype(int)
                    jind = np.floor(yg / dyr).astype(int)
                    ind = iind * nmax + jind
                    ind[iind < 0] = -999
                    ind[jind < 0] = -999
                    ind[iind >= mmax] = -999
                    ind[jind >= nmax] = -999

                    ingrid = np.isin(ind, nm_lev[ilev], assume_unique=False)
                    incell = np.where(ingrid)

                    if incell[0].size > 0:
                        try:
                            cell_indices = (
                                binary_search(nm_lev[ilev], ind[incell[0], incell[1]])
                                + i0_lev[ilev]
                            )
                            indx[incell[0], incell[1]] = cell_indices
                        except Exception:
                            logger.error("Error in binary search for cell indices")

                if np.any(indx >= 0):
                    if not path_okay:
                        if not os.path.exists(zoom_path_i):
                            makedir(zoom_path_i)
                            path_okay = True

                    if zbtile is not None:
                        ibad = np.where(zbtile > 0.0)
                        indx[ibad] = -999.0
                    elif osm_tile is not None:
                        ibad = np.where(osm_tile < 0.5)
                        indx[ibad] = -999.0

                    int2png(indx, file_name)

def make_osm_mask_tiles(
    grid: Any,
    output_folder: str,
    osm_geometry_path: str,
    zoom_range: list[int] | None = None,
) -> None:
    """Create mask tiles from OpenStreetMap polygons.

    Polygons in the input geometry file are masked (0); pixels outside them are valid
    (1). For example, pass OSM land polygons to mask land from a coastal model domain.

    Parameters
    ----------
    grid : Any
        xarray grid dataset with geographic reference (x0, y0, dx, dy, nmax, mmax, rotation).
        Used to determine the extent/bounding box for tiling.
    output_folder : str
        Output directory for the mask PNG tile pyramid.
    osm_geometry_path : str
        Path to an OpenStreetMap polygon dataset. Its polygons are the areas to mask.
    zoom_range : list[int] | None
        Two-element list [min_zoom, max_zoom] for tile resolution (independent of model).
        Controls tile resolution: zoom 0 (1 tile world-wide) to 13+ (fine resolution).
        If None, defaults to [0, 13].
    Raises
    ------
    FileNotFoundError
        If osm_geometry_path does not exist.
    """
    if zoom_range is None:
        zoom_range = [0, 13]

    if not os.path.exists(osm_geometry_path):
        raise FileNotFoundError(f"OSM geometry GeoPackage not found: {osm_geometry_path}")

    # Keep the extent and CRS calculation identical to make_index_tiles_quadtree.
    dx = grid.attrs["dx"]
    dy = grid.attrs["dy"]
    bnds = grid.grid.bounds
    xmin = bnds[0] - 2 * dx
    xmax = bnds[2] + 2 * dx
    ymin = bnds[1] - 2 * dy
    ymax = bnds[3] + 2 * dy
    crs = grid.crs.to_numpy()
    grid_crs = CRS.from_user_input(crs)

    transformer_to_geo = Transformer.from_crs(
        crs, CRS.from_epsg(4326), always_xy=True
    )
    lon_min, lat_min = transformer_to_geo.transform(xmin, ymin)
    lon_max, lat_max = transformer_to_geo.transform(xmax, ymax)
    lon_range = [lon_min, lon_max]
    lat_range = [lat_min, lat_max]

    logger.debug(f"Loading OSM geometry from {osm_geometry_path}")
    # Load WITHOUT bbox filtering first (bbox needs to be in file CRS)
    geom_gdf = gpd.read_file(osm_geometry_path)
    logger.debug(
        f"OSM GeoPackage has {len(geom_gdf)} total features, CRS: {geom_gdf.crs}"
    )

    if geom_gdf.empty:
        logger.warning(
            "OSM geometry file is empty; creating tiles with all pixels valid"
        )
        geom_polygons = []
    else:
        logger.debug("Grid CRS: %s, OSM CRS: %s", crs, geom_gdf.crs)

        # Reproject OSM to grid CRS if needed
        if geom_gdf.crs != grid_crs:
            logger.debug(
                "Reprojecting OSM geometry from %s to %s", geom_gdf.crs, crs
            )
            geom_gdf = geom_gdf.to_crs(crs)

        logger.debug(
            f"Grid bbox: x=[{xmin:.4f}, {xmax:.4f}], "
            f"y=[{ymin:.4f}, {ymax:.4f}]"
        )
        geom_gdf_filtered = geom_gdf.cx[xmin:xmax, ymin:ymax]
        logger.debug("After bbox filter: %s OSM polygons", len(geom_gdf_filtered))

        geom_gdf_3857 = geom_gdf_filtered.to_crs(epsg=3857)
        geom_polygons_3857 = geom_gdf_3857.geometry.tolist()
        spatial_index = geom_gdf_3857.sindex
        geom_polygons = geom_gdf_filtered.geometry.tolist()
        logger.debug(f"Loaded {len(geom_polygons)} OSM polygons within model extent")
    if geom_gdf.empty:
        geom_polygons_3857 = []
        spatial_index = None

    logger.info(
        f"OSM polygons intersecting the grid extent: {len(geom_polygons)}"
    )

    # Generate mask tiles at specified zoom levels (resolution independent of model)
    npix = 256
    transformer_geo_to_3857 = Transformer.from_crs(
        CRS.from_epsg(4326), CRS.from_epsg(3857), always_xy=True
    )

    logger.debug(
        f"Grid extent in geographic coords: lon [{lon_min:.4f}, {lon_max:.4f}], "
        f"lat [{lat_min:.4f}, {lat_max:.4f}]"
    )

    for iz in range(zoom_range[0], zoom_range[1] + 1):
        ix0, iy0 = deg2num(lat_range[1], lon_range[0], iz)
        ix1, iy1 = deg2num(lat_range[0], lon_range[1], iz)

        covered_pixels = 0
        total_pixels = 0
        written_tiles = 0
        roundtrip_verified = False

        for x_tile in range(ix0, ix1 + 1):
            for y_tile in range(iy0, iy1 + 1):
                tile_dir = os.path.join(output_folder, str(iz), str(x_tile))
                makedir(tile_dir)

                # Get tile bounds in geographic coordinates
                # num2deg(xtile, ytile, zoom) returns upper-left corner (lat, lon)
                lat_top, lon_left = num2deg(x_tile, y_tile, iz)
                lat_bottom, lon_right = num2deg(x_tile + 1, y_tile + 1, iz)

                # Transform tile bounds to Web Mercator for rasterio affine
                x_left_3857, y_top_3857 = transformer_geo_to_3857.transform(lon_left, lat_top)
                x_right_3857, y_bottom_3857 = transformer_geo_to_3857.transform(lon_right, lat_bottom)
                tile_bounds = ShapelyPolygon(
                    [
                        (x_left_3857, y_top_3857),
                        (x_right_3857, y_top_3857),
                        (x_right_3857, y_bottom_3857),
                        (x_left_3857, y_bottom_3857),
                    ]
                )

                # Create affine transform for this tile in Web Mercator
                pixel_width = (x_right_3857 - x_left_3857) / npix
                pixel_height = (y_bottom_3857 - y_top_3857) / npix  # This will be negative; keep it!

                affine_transform = Affine(
                    pixel_width, 0, x_left_3857,
                    0, pixel_height, y_top_3857
                )


                geom_polys_3857 = []
                if spatial_index is not None:
                    candidate_indices = spatial_index.query(tile_bounds)
                    geom_polys_3857 = [
                        (geom_polygons_3857[int(index)], 0)
                        for index in candidate_indices
                        if geom_polygons_3857[int(index)].intersects(tile_bounds)
                    ]

                # Initialize tile: 1=valid (unmasked), rasterize geometry as 0 (masked)
                mask_data = np.full((npix, npix), 1, dtype=np.uint8)

                if geom_polys_3857:
                    mask_data = rasterize(
                        geom_polys_3857,
                        out_shape=(npix, npix),
                        transform=affine_transform,
                        fill=1,
                        dtype=np.uint8,
                    )

                # Write mask tile
                file_name = os.path.join(tile_dir, f"{y_tile}.png")
                int2png(mask_data.astype(np.int32), file_name)
                if not os.path.isfile(file_name) or os.path.getsize(file_name) == 0:
                    raise OSError(f"Mask tile was not written: {file_name}")
                if not roundtrip_verified:
                    decoded_mask = png2int(file_name, -999)
                    if not np.array_equal(decoded_mask, mask_data):
                        raise OSError(
                            f"Mask tile failed PNG round-trip verification: {file_name}"
                        )
                    roundtrip_verified = True

                covered_pixels += int(np.count_nonzero(mask_data == 0))
                total_pixels += mask_data.size
                written_tiles += 1

        coverage = 100.0 * covered_pixels / total_pixels if total_pixels else 0.0
        logger.info(
            f"Zoom {iz}: {covered_pixels:,}/{total_pixels:,} pixels covered "
            f"({coverage:.2f}%); {written_tiles} tiles written and checked; "
            f"{int(roundtrip_verified)} round-trip verified"
        )

    logger.info(f"OSM mask tiles created and verified in {output_folder}")


def index_tiles_from_raster(
    input_raster: str,
    output_folder: str,
    zoom_range: list[int] | None = None,
) -> None:
    """Generate PNG slippy map tiles from a raster file with integer index values.

    This is a simplified wrapper for creating tiles from a pre-computed raster
    (e.g., binary mask from OSM data, cell indices). The raster is re-projected
    to Web Mercator and tiled at specified zoom levels.

    Parameters
    ----------
    input_raster : str
        Path to input raster file (GeoTIFF, etc.) with integer values.
        Values will be cast to int32 for tile generation.
    output_folder : str
        Output directory for the PNG tile pyramid.
    zoom_range : list[int] | None
        Two-element list [min_zoom, max_zoom] for tile generation.
        If None, defaults to [0, 13].

    Raises
    ------
    FileNotFoundError
        If the input raster does not exist.
    """
    if zoom_range is None:
        zoom_range = [0, 13]

    if not os.path.exists(input_raster):
        raise FileNotFoundError(f"Input raster not found: {input_raster}")

    npix = 256

    # Read input raster metadata
    with rasterio.open(input_raster) as src:
        src_crs = src.crs
        src_transform = src.transform
        src_width = src.width
        src_height = src.height
        bounds = src.bounds
        data = src.read(1).astype(np.int32)

    # Get raster bounds in lat/lon
    transformer = Transformer.from_crs(src_crs, CRS.from_epsg(4326), always_xy=True)
    lon_min, lat_min = transformer.transform(bounds.left, bounds.bottom)
    lon_max, lat_max = transformer.transform(bounds.right, bounds.top)
    lon_range = [lon_min, lon_max]
    lat_range = [lat_min, lat_max]

    # Transformer for Web Mercator conversions
    transformer_a = Transformer.from_crs(
        CRS.from_epsg(4326), CRS.from_epsg(3857), always_xy=True
    )
    transformer_b = Transformer.from_crs(
        CRS.from_epsg(3857), src_crs, always_xy=True
    )

    os.makedirs(output_folder, exist_ok=True)

    for izoom in range(zoom_range[0], zoom_range[1] + 1):
        logger.info(f"Generating raster tiles at zoom level {izoom}")

        zoom_path = os.path.join(output_folder, str(izoom))

        dxy = (40075016.686 / npix) / 2**izoom
        xx = np.linspace(0.0, (npix - 1) * dxy, num=npix)
        yy = xx[:]
        xv, yv = np.meshgrid(xx, yy)

        ix0, iy0 = deg2num(lat_range[1], lon_range[0], izoom)
        ix1, iy1 = deg2num(lat_range[0], lon_range[1], izoom)

        for i in range(ix0, ix1 + 1):
            path_okay = False
            zoom_path_i = os.path.join(zoom_path, str(i))

            for j in range(iy0, iy1 + 1):
                file_name = os.path.join(zoom_path_i, f"{j}.png")

                lat, lon = num2deg(i, j, izoom)
                xo, yo = transformer_a.transform(lon, lat)

                x = xo + xv[:] + 0.5 * dxy
                y = yo - yv[:] - 0.5 * dxy

                x, y = transformer_b.transform(x, y)

                # Map to raster pixel coordinates
                col = (x - bounds.left) / (bounds.right - bounds.left) * src_width
                row = (bounds.top - y) / (bounds.top - bounds.bottom) * src_height

                col = np.clip(col, 0, src_width - 1).astype(int)
                row = np.clip(row, 0, src_height - 1).astype(int)

                # Sample raster values
                tile_data = data[row, col].astype(np.int32)

                # Only write tile if it has non-zero values
                if np.any(tile_data != 0) or np.any(tile_data != -999):
                    if not path_okay:
                        if not os.path.exists(zoom_path_i):
                            makedir(zoom_path_i)
                            path_okay = True

                    int2png(tile_data, file_name)

    logger.info(f"? Raster tiles generated successfully in {output_folder}")

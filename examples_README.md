# OSM-masked SFINCS index tiles

This example prepares model-cell index tiles with land polygons from
OpenStreetMap masked out. It is an offline preprocessing step; the forecast
continues to read the resulting index tiles through the standard index path.

## Run

```powershell
python create_osm_index_tiles_example.py `
  --grid-file "C:\models\sfincs\sfincs.nc" `
  --osm-geometry "C:\data\osm_landareas.gpkg" `
  --model-path "C:\models\sfincs" `
  --zoom-range 0 10
```

The script requires `xugrid` to read the SFINCS grid, in addition to the
dependencies installed with `cht_tiling`.

## Output

- OSM mask input tiles are written to `tiling_osm\osm_mask\<zoom>\<x>\<y>.png`.
- Final model-cell index tiles are written to
  `tiling\indices\<zoom>\<x>\<y>.png`, the standard location used by CoSMoS.

The mask encodes `0` for pixels covered by the supplied polygons and `1` for
pixels outside them. Use land polygons to mask land in a coastal model. The
mask and index tiles must use the same zoom range; the index generator raises
an error if a requested mask tile is missing.

The OSM mask PNGs are integer-encoded input data, not display images. The final
index tiles use the normal `cht_tiling` model-cell index format.

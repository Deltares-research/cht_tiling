from types import SimpleNamespace

import numpy as np
from PIL import Image

from cht_tiling.rgba_tiles import make_rgba_tiles
from cht_tiling.utils import int2png


def test_water_level_tiles_work_without_topobathy_and_clear_invalid_indices(
    tmp_path,
):
    index_path = tmp_path / "indices"
    index_tile_path = index_path / "0" / "0"
    index_tile_path.mkdir(parents=True)

    indices = np.zeros((256, 256), dtype=np.int32)
    indices[0, 0] = -1
    int2png(indices, str(index_tile_path / "0.png"))

    output_path = tmp_path / "water_level"
    stale_tile_path = output_path / "0" / "0" / "0.png"
    stale_tile_path.parent.mkdir(parents=True)
    Image.new("RGBA", (256, 256), (0, 0, 255, 255)).save(stale_tile_path)

    twm = SimpleNamespace(
        index_path=str(index_path),
        path=str(output_path),
        data=np.array([1.0]),
        parameter="water_level",
        topo_path=None,
        zoom_range=[0, 0],
        caxis=[0.0, 2.0],
        color_values=[{"lower_value": 0.0, "upper_value": 2.0, "rgb": [255, 0, 0]}],
        zbmax=0.0,
        minimum_depth=0.0,
        merge=True,
        quiet=True,
    )

    make_rgba_tiles(twm)

    result = np.asarray(Image.open(stale_tile_path).convert("RGBA"))
    assert result[0, 0].tolist() == [0, 0, 0, 0]
    assert result[1, 1, 3] == 255

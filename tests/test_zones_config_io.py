import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from queue_analytics.config import AnalyticsConfig, load_config
from queue_analytics.io import load_tracks, save_tracks, validate_tracks, MOT_COLUMNS
from queue_analytics.zones import points_in_polygon, polygon_area, polygon_centroid

SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_point_in_polygon_basic():
    inside = points_in_polygon([[5, 5], [11, 5], [-1, 5], [5, 11]], SQUARE)
    assert inside.tolist() == [True, False, False, False]


def test_point_in_concave_polygon():
    L = [[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]]
    assert points_in_polygon([[2, 8]], L)[0]
    assert not points_in_polygon([[8, 8]], L)[0]


def test_area_and_centroid():
    assert abs(polygon_area(SQUARE) - 100) < 1e-9
    cx, cy = polygon_centroid(SQUARE)
    assert abs(cx - 5) < 1e-9 and abs(cy - 5) < 1e-9


def test_config_defaults_and_override():
    cfg = load_config(overrides={"behaviour": {"min_wait_s": 5.0}, "fps": 30})
    assert cfg.behaviour.min_wait_s == 5.0 and cfg.fps == 30
    assert cfg.behaviour.break_s == AnalyticsConfig().behaviour.break_s


def test_config_unknown_key_and_validation():
    for bad in ({"behaviour": {"nope": 1}}, {"fps": -1}, {"zones": {"queue_polygon": [[0, 0]]}}):
        try:
            load_config(overrides=bad)
        except (KeyError, ValueError):
            continue
        raise AssertionError(f"should have rejected {bad}")


def test_default_yaml_loads():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    assert cfg.fps == 25 and len(cfg.zones.queue_polygon) == 4


def test_io_roundtrip_and_mot17_columns():
    text = "1,3,100,200,50,120,1,1,0.8\n2,3,101,200,50,120,1,1,0.9\n"
    df = load_tracks(io.StringIO(text))           # MOT17 gt.txt style (9 columns)
    assert list(df.columns) == ["frame", "track_id", "x", "y", "w", "h", "conf"]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.txt"
        save_tracks(df, p)
        assert np.allclose(load_tracks(p)[["x", "y"]].to_numpy(), df[["x", "y"]].to_numpy())


def test_io_rejects_duplicates():
    try:
        load_tracks(io.StringIO("1,1,0,0,10,10,1\n1,1,0,0,10,10,1\n"))
    except ValueError:
        return
    raise AssertionError("duplicate rows must be rejected")


@pytest.mark.parametrize("column,value", [("w", np.nan), ("h", np.inf), ("x", -np.inf),
                                           ("frame", 1.5), ("track_id", .5), ("frame", 0),
                                           ("track_id", -1)])
def test_io_rejects_nonfinite_and_invalid_identifiers(column, value):
    tracks = pd.DataFrame([[1, 0, 0, 0, 10, 20, .9]], columns=MOT_COLUMNS)
    tracks[column] = value
    with pytest.raises(ValueError):
        validate_tracks(tracks)


def test_empty_observations_are_rejected_with_clear_error():
    with pytest.raises(ValueError, match="at least one observation"):
        validate_tracks(pd.DataFrame(columns=MOT_COLUMNS))

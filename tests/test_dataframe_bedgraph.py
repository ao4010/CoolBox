import pandas as pd
import pytest
import matplotlib.pyplot as plt

from coolbox.api import *
from coolbox.core.track.hist.base import HistBase
from coolbox.core.track.base import Track


def _insulation_df():
    return pd.DataFrame({
        "chrom": ["chr9"] * 4,
        "start": [4000000, 4002000, 4004000, 4006000],
        "end": [4002000, 4004000, 4006000, 4008000],
        "4kb": [0.1, 0.2, 0.3, 0.4],
        "10kb": [-0.1, -0.2, -0.3, -0.4],
    })


def test_dataframe_bedgraph_is_a_track_and_bedgraph():
    df = _insulation_df()
    track = DataFrameBedGraph(df, "10kb")
    assert isinstance(track, BedGraph)
    assert isinstance(track, HistBase)
    assert isinstance(track, Track)


def test_dataframe_bedgraph_missing_column_raises():
    df = _insulation_df()
    with pytest.raises(ValueError):
        DataFrameBedGraph(df, "20kb")


def test_dataframe_bedgraph_fetch_data(test_interval):
    df = _insulation_df()
    track = DataFrameBedGraph(df, "10kb")
    out = track.fetch_data(test_interval)
    assert list(out.columns) == ["chrom", "start", "end", "value"]
    assert out.shape[0] == 4
    assert list(out["value"]) == [-0.1, -0.2, -0.3, -0.4]


def test_dataframe_bedgraph_plot_through_frame(test_interval, tmp_dir):
    df = _insulation_df()
    frame = XAxis() + DataFrameBedGraph(df, "4kb", title="Insulation (4kb)")
    frame.goto(test_interval)
    fig = frame.plot(test_interval)
    fig.savefig(f"{tmp_dir}/test_dataframe_bedgraph.pdf")

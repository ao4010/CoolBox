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


def test_dataframe_bedgraph_label_defaults_to_value_col():
    df = _insulation_df()
    track = DataFrameBedGraph(df, "10kb")
    assert track.properties['label'] == "10kb"


def test_show_legend_defaults_to_off(test_interval):
    # show_legend defaults to False, which format_properties (Track.__init__)
    # converts to the string 'no' - a bare truthiness check on that string
    # would incorrectly call ax.legend() for every track that never asked
    # for one.
    df = _insulation_df()
    track = DataFrameBedGraph(df, "4kb", style="line")
    assert track.properties['show_legend'] == 'no'

    fig, ax = plt.subplots()
    track.plot(ax, test_interval)
    track.plot_coverages(ax, test_interval, None)

    # get_legend_handles_labels() reports any labeled artist regardless of
    # whether a legend was drawn - the real check is get_legend().
    assert ax.get_legend() is None


def test_dataframe_bedgraph_show_legend_with_coverage_overlay(test_interval):
    # Overlaying a second window size via track_to_coverage, with
    # show_legend=True on the base track, should produce one legend entry
    # per curve once both have been drawn.
    df = _insulation_df()
    Coverage = track_to_coverage(DataFrameBedGraph)

    base = DataFrameBedGraph(df, "4kb", style="line", show_legend=True)
    overlay = Coverage(df, "10kb", style="line")
    combined = base + overlay

    fig, ax = plt.subplots()
    combined.plot(ax, test_interval)
    combined.plot_coverages(ax, test_interval, None)

    _, labels = ax.get_legend_handles_labels()
    assert labels == ["4kb", "10kb"]
    assert ax.get_legend() is not None


def test_show_legend_is_shared_by_other_hist_tracks(data_dir, test_itv, test_interval):
    # show_legend/label live on HistBase, not just DataFrameBedGraph - a
    # plain BigWig should get the same behavior with no extra wiring.
    bw = BigWig(f"{data_dir}/bigwig_{test_itv}.bw", style="line", label="signal", show_legend=True)

    fig, ax = plt.subplots()
    bw.plot(ax, test_interval)
    bw.plot_coverages(ax, test_interval, None)

    _, labels = ax.get_legend_handles_labels()
    assert labels == ["signal"]
    assert ax.get_legend() is not None

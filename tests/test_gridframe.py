import matplotlib.figure
import pytest

from coolbox.api import *
from coolbox.utilities import cm2inch


def _bigwig_frame(data_dir, test_itv, test_interval, n_bigwigs=1):
    frame = XAxis()
    for _ in range(n_bigwigs):
        frame = frame + BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    frame.goto(test_interval)
    return frame


def test_gridframe_basic(data_dir, test_itv, test_interval, tmp_dir):
    frame1 = _bigwig_frame(data_dir, test_itv, test_interval)
    frame2 = _bigwig_frame(data_dir, test_itv, test_interval)

    grid = GridFrame(1, 2)
    grid[0, 0] = frame1
    grid[0, 1] = frame2
    fig = grid.plot()

    assert isinstance(fig, matplotlib.figure.Figure)
    fig.savefig(f"{tmp_dir}/test_gridframe_basic.pdf")


def test_gridframe_natural_size_padding(data_dir, test_itv, test_interval, tmp_dir):
    # frame1 is shorter (1 track) than frame2 (2 tracks); they share a row.
    frame1 = _bigwig_frame(data_dir, test_itv, test_interval, n_bigwigs=1)
    frame2 = _bigwig_frame(data_dir, test_itv, test_interval, n_bigwigs=2)

    w1, h1 = frame1.natural_size()
    w2, h2 = frame2.natural_size()
    assert h2 > h1  # frame2 should be taller, having an extra track

    grid = GridFrame(1, 2, wspace=1.0)
    grid[0, 0] = frame1
    grid[0, 1] = frame2
    fig = grid.plot()

    # Row height should be governed by the taller frame, and total figure
    # size should match the cm->inch math GridFrame computed, not an
    # arbitrary matplotlib default.
    expected_w, expected_h = cm2inch(w1 + w2 + 1.0, max(h1, h2))
    actual_w, actual_h = fig.get_size_inches()
    assert actual_w == pytest.approx(expected_w, rel=1e-4)
    assert actual_h == pytest.approx(expected_h, rel=1e-4)

    fig.savefig(f"{tmp_dir}/test_gridframe_padding.pdf")


def test_gridframe_span(data_dir, test_itv, test_interval, tmp_dir):
    frame_top = _bigwig_frame(data_dir, test_itv, test_interval)
    frame_bl = _bigwig_frame(data_dir, test_itv, test_interval)
    frame_br = _bigwig_frame(data_dir, test_itv, test_interval)

    grid = GridFrame(2, 2)
    grid[0, :] = frame_top  # spans both columns
    grid[1, 0] = frame_bl
    grid[1, 1] = frame_br
    fig = grid.plot()

    assert isinstance(fig, matplotlib.figure.Figure)
    fig.savefig(f"{tmp_dir}/test_gridframe_span.pdf")


def test_gridframe_requires_goto(data_dir, test_itv):
    frame = XAxis() + BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    # frame.goto(...) was never called - current_range is None.
    grid = GridFrame(1, 1)
    grid[0, 0] = frame
    with pytest.raises(ValueError):
        grid.plot()


def test_gridframe_out_of_bounds():
    grid = GridFrame(2, 2)
    with pytest.raises(IndexError):
        grid[2, 0] = XAxis()


def test_sync_value_range(data_dir, test_itv, test_interval):
    bw1 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    bw2 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")

    min_, max_ = sync_value_range([bw1, bw2], test_interval)

    assert bw1.properties['min_value'] == min_
    assert bw1.properties['max_value'] == max_
    assert bw2.properties['min_value'] == min_
    assert bw2.properties['max_value'] == max_


def test_sync_value_range_explicit(data_dir, test_itv, test_interval):
    bw1 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    bw2 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")

    min_, max_ = sync_value_range([bw1, bw2], test_interval, min_value=-5, max_value=5)

    assert min_ == -5 and max_ == 5
    assert bw1.properties['min_value'] == -5
    assert bw2.properties['max_value'] == 5


def test_sync_value_range_str_gr_and_log_transform(data_dir, test_itv):
    # Cool defaults to style='window' (HicMatBase.fetch_window_genome_range
    # requires a real GenomeRange, not a str) and transform='log' (so the
    # synced range must be in log space, not the raw 0-1 contact range).
    cool1 = Cool(f"{data_dir}/cool_{test_itv}.mcool")
    cool2 = Cool(f"{data_dir}/cool_{test_itv}.mcool")

    min_, max_ = sync_value_range([cool1, cool2], "chr9:4000000-6000000")

    assert max_ < 0  # log of a contact frequency in (0, 1) is negative
    assert cool1.properties['min_value'] == min_
    assert cool2.properties['max_value'] == max_


def test_sync_value_range_excludes_matrix_floor(data_dir, test_itv, test_interval):
    # In this test region, most bins have no observed contacts and are
    # filled with fill_zero_nan's tiny sentinel before the log transform,
    # producing a large negative outlier floor that isn't real signal.
    # sync_value_range must exclude it from min_value, the same way
    # HicMatBase.matrix_val_range's own 'auto' mode already does.
    import numpy as np

    cool1 = Cool(f"{data_dir}/cool_{test_itv}.mcool")
    cool2 = Cool(f"{data_dir}/cool_{test_itv}.mcool")

    arr = np.asarray(cool1.fetch_plot_data(test_interval))
    finite = arr[np.isfinite(arr)]
    floor = finite.min()
    assert (finite == floor).sum() > finite.size / 2  # confirms this test data hits the bug

    min_, max_ = sync_value_range([cool1, cool2], test_interval)

    assert min_ > floor
    assert min_ == finite[finite > floor].min()
    assert cool1.properties['min_value'] == min_


def test_sync_value_range_percentile_matches_minmax_at_0_100(data_dir, test_itv, test_interval):
    bw1 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    bw2 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    min_lit, max_lit = sync_value_range([bw1, bw2], test_interval)

    bw3 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    bw4 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    min_pct, max_pct = sync_value_range([bw3, bw4], test_interval, percentile=(0, 100))

    assert min_pct == pytest.approx(min_lit)
    assert max_pct == pytest.approx(max_lit)


def test_sync_value_range_percentile_narrower_than_minmax(data_dir, test_itv, test_interval):
    bw1 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    bw2 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    min_lit, max_lit = sync_value_range([bw1, bw2], test_interval)

    bw3 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    bw4 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    min_pct, max_pct = sync_value_range([bw3, bw4], test_interval, percentile=(25, 75))

    assert min_pct >= min_lit
    assert max_pct <= max_lit
    assert (min_pct, max_pct) != (min_lit, max_lit)


def test_sync_value_range_percentile_excludes_matrix_floor(data_dir, test_itv, test_interval):
    # Even a low percentile must not land on the sentinel floor - it's
    # excluded from the pooled data before percentiles are computed at all,
    # not just clipped away by chance.
    import numpy as np

    cool1 = Cool(f"{data_dir}/cool_{test_itv}.mcool")
    cool2 = Cool(f"{data_dir}/cool_{test_itv}.mcool")

    arr = np.asarray(cool1.fetch_plot_data(test_interval))
    finite = arr[np.isfinite(arr)]
    floor = finite.min()

    min_, max_ = sync_value_range([cool1, cool2], test_interval, percentile=(1, 99))

    assert min_ > floor
    assert cool1.properties['min_value'] == min_


def test_sync_value_range_percentile_respects_explicit_override(data_dir, test_itv, test_interval):
    bw1 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")
    bw2 = BigWig(f"{data_dir}/bigwig_{test_itv}.bw")

    min_, max_ = sync_value_range([bw1, bw2], test_interval, min_value=-100, percentile=(2, 98))

    assert min_ == -100
    assert bw1.properties['min_value'] == -100

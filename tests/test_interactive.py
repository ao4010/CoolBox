import numpy as np
import pandas as pd
import pytest

from coolbox.interactive import (
    ContactPanel, InteractiveContactGrid, MultiResolutionCooler,
    color_limits, pack_genes, pack_labeled_genes, prepare_matrix, read_gene_annotations, split_matrix,
)


@pytest.fixture
def mcool_path(data_dir):
    return f"{data_dir}/cool_chr9_4000000_6000000.mcool"


@pytest.fixture
def gene_bed_path(data_dir):
    return f"{data_dir}/bed6_chr9_4000000_6000000.bed"


def test_resolutions_discovered_from_numbered_groups(mcool_path):
    multi_cooler = MultiResolutionCooler(mcool_path)
    assert multi_cooler.resolutions[0] == 5000
    assert multi_cooler.resolutions == sorted(multi_cooler.resolutions)


def test_pick_resolution_is_finest_within_bin_budget(mcool_path):
    multi_cooler = MultiResolutionCooler(mcool_path)
    assert multi_cooler.pick_resolution(500_000, max_bins=500) == 5000
    assert multi_cooler.pick_resolution(2_000_000, max_bins=100) == 20000
    assert multi_cooler.pick_resolution(10 ** 12, max_bins=10) == multi_cooler.resolutions[-1]


def test_chrom_name_tolerates_chr_prefix(mcool_path):
    multi_cooler = MultiResolutionCooler(mcool_path)
    assert multi_cooler.chrom_name('chr9') == '9'
    with pytest.raises(KeyError):
        multi_cooler.chrom_name('chrUnknown')


def test_fetch_returns_bin_aligned_window(mcool_path):
    multi_cooler = MultiResolutionCooler(mcool_path)
    window = ('chr9', 4_002_000, 4_102_000)
    matrix, row_starts, column_starts = multi_cooler.fetch(window, window, 10000, balance=False)
    assert matrix.shape == (len(row_starts), len(column_starts))
    assert row_starts[0] == 4_000_000
    assert np.all(np.diff(column_starts) == 10000)
    assert np.nansum(matrix) > 0


def test_fetch_off_diagonal_window(mcool_path):
    multi_cooler = MultiResolutionCooler(mcool_path)
    matrix, row_starts, column_starts = multi_cooler.fetch(
        ('chr9', 4_000_000, 4_100_000), ('chr9', 4_500_000, 4_700_000), 10000, balance=True)
    assert matrix.shape == (10, 20)
    assert column_starts[0] == 4_500_000


def test_prepare_matrix_masks_by_genomic_distance():
    starts = np.arange(0, 1000, 100)
    matrix = np.ones((10, 10))
    prepared = prepare_matrix(matrix, starts, starts, exclude_diagonal=200, log=False)
    assert np.isnan(prepared[0, 2])
    assert prepared[0, 3] == 1
    assert matrix[0, 0] == 1


def test_prepare_matrix_log_drops_nonpositive():
    starts = np.arange(0, 300, 100)
    matrix = np.array([[0.0, 10.0, 100.0]] * 3)
    prepared = prepare_matrix(matrix, starts, starts, exclude_diagonal=None, log=True)
    assert np.isnan(prepared[0, 0])
    assert prepared[0, 2] == pytest.approx(2.0)


def test_color_limits_percentile_and_overrides():
    matrix = np.arange(101, dtype=float).reshape(1, -1)
    assert color_limits([matrix], 90, None, None) == (0.0, pytest.approx(90.0))
    assert color_limits([matrix], 90, 5.0, 50.0) == (5.0, 50.0)
    assert color_limits([np.full((2, 2), np.nan)], 90, None, None) == (0.0, 1.0)


def test_read_gene_annotations_and_packing(gene_bed_path):
    genes = read_gene_annotations(gene_bed_path)
    assert list(genes.columns) == ['chrom', 'start', 'end', 'name', 'strand']
    overlapping = pd.DataFrame({'start': [0, 50, 200], 'end': [100, 150, 300]})
    assert pack_genes(overlapping) == [0, 1, 0]


def test_read_gene_annotations_accepts_gene_column():
    table = pd.DataFrame({'chrom': ['chr9'], 'start': [1], 'end': [2], 'gene': ['hb']})
    genes = read_gene_annotations(table)
    assert genes.loc[0, 'name'] == 'hb'
    assert genes.loc[0, 'strand'] == '.'


def test_grid_builds_and_refetches_on_zoom(mcool_path, gene_bed_path):
    panels = {
        (0, 0): ContactPanel('raw', mcool_path, balance=False),
        (0, 1): ContactPanel('balanced', mcool_path, balance=True),
    }
    grid = InteractiveContactGrid(panels, 'chr9:4,000,000-6,000,000', genes=gene_bed_path,
                                  markers=[4_500_000], max_bins=100, exclude_diagonal=10000)
    assert grid.resolution == 40000
    first_heatmap = grid.figure.data[0]
    assert np.asarray(first_heatmap.z).ndim == 2
    assert first_heatmap.zmax > first_heatmap.zmin
    assert len(grid.figure.data[2].x) > 0

    grid.figure.layout.xaxis.range = [4_400_000, 4_600_000]
    grid.figure.layout.yaxis.range = [4_600_000, 4_400_000]
    assert grid.resolution == 5000
    assert grid.x_range == (4_400_000, 4_600_000)

    grid.reset()
    assert grid.resolution == 40000
    assert list(grid.figure.layout.xaxis2.range) == [4_000_000, 6_000_000]


def test_grid_per_panel_color_and_fixed_limits(mcool_path):
    panels = {(0, 0): ContactPanel('a', mcool_path), (1, 0): ContactPanel('b', mcool_path, balance=True)}
    grid = InteractiveContactGrid(panels, 'chr9:4000000-5000000', shared_color=False, max_bins=200)
    assert grid.figure.data[0].zmax != grid.figure.data[1].zmax
    grid.set_color_range(0.0, 1.0)
    assert (grid.figure.data[1].zmin, grid.figure.data[1].zmax) == (0.0, 1.0)


def test_grid_requires_panels():
    with pytest.raises(ValueError):
        InteractiveContactGrid({}, 'chr9:4000000-5000000')


def test_pick_resolution_respects_min_resolution(mcool_path):
    multi_cooler = MultiResolutionCooler(mcool_path)
    assert multi_cooler.pick_resolution(500_000, max_bins=500, min_resolution=7000) == 10000
    assert multi_cooler.pick_resolution(500_000, max_bins=500, min_resolution=10 ** 9) == multi_cooler.resolutions[-1]


def test_grid_never_fetches_finer_than_min_resolution(mcool_path):
    grid = InteractiveContactGrid({(0, 0): ContactPanel('a', mcool_path)}, 'chr9:4000000-4020000',
                                  min_resolution=20000)
    assert grid.resolution == 20000


def test_goto_accepts_gene_names(mcool_path, gene_bed_path):
    grid = InteractiveContactGrid({(0, 0): ContactPanel('a', mcool_path)}, 'SLC1A1',
                                  genes=gene_bed_path, gene_flank=10_000)
    assert grid.x_range == (4_480_426, 4_597_469)
    assert grid.markers == [4_490_426, 4_587_469]
    grid.goto('chr9:5,000,000-5,500,000')
    assert grid.x_range == (5_000_000, 5_500_000)
    grid.goto('glis3')
    assert grid.markers == [3_824_127, 4_300_035]


def test_unknown_gene_reports_in_status(mcool_path, gene_bed_path):
    grid = InteractiveContactGrid({(0, 0): ContactPanel('a', mcool_path)}, 'chr9:4000000-5000000',
                                  genes=gene_bed_path)
    grid._region_box.value = 'NOT_A_GENE'
    grid._go_from_box()
    assert 'not found' in grid._status.value
    assert grid.x_range == (4_000_000, 5_000_000)


def test_show_genes_controls_gene_tracks(mcool_path, gene_bed_path):
    panels = {(0, 0): ContactPanel('a', mcool_path, show_genes=False),
              (0, 1): ContactPanel('b', mcool_path),
              (1, 0): ContactPanel('c', mcool_path, show_genes=False),
              (1, 1): ContactPanel('d', mcool_path)}
    grid = InteractiveContactGrid(panels, 'chr9:4000000-5000000', genes=gene_bed_path)
    assert set(grid._gene_axes) == {(0, 1), (1, 1)}
    assert len(grid.figure.data) == 4 + 2 * 2


def test_layout_keeps_maps_square_and_colorbars_in_gutter(mcool_path):
    panels = {(0, 0): ContactPanel('a', mcool_path), (0, 1): ContactPanel('b', mcool_path)}
    grid = InteractiveContactGrid(panels, 'chr9:4000000-5000000', shared_color=False, panel_size=300)
    width, height = grid.figure.layout.width, grid.figure.layout.height
    for position, (x_domain, y_domain) in grid._panel_domains.items():
        assert (x_domain[1] - x_domain[0]) * width == pytest.approx(300)
        assert (y_domain[1] - y_domain[0]) * height == pytest.approx(300)
    left_colorbar_end = grid.figure.data[0].colorbar.x * width + grid.figure.data[0].colorbar.thickness + 45
    right_tick_labels_start = grid._panel_domains[(0, 1)][0][0] * width - grid.LEFT_GUTTER
    assert left_colorbar_end <= right_tick_labels_start

    grid.set_panel_size(200)
    assert grid.figure.layout.width < width


def test_lock_aspect_applies_single_axis_zoom_to_both(mcool_path, gene_bed_path):
    grid = InteractiveContactGrid({(0, 0): ContactPanel('a', mcool_path)}, 'chr9:4000000-5000000',
                                  genes=gene_bed_path)
    gene_x_axis, _ = grid._gene_axes[(0, 0)]
    grid.figure.layout[grid._layout_key(gene_x_axis)].range = [4_400_000, 4_600_000]
    assert grid.x_range == (4_400_000, 4_600_000)
    assert grid.y_range == (4_400_000, 4_600_000)

    grid.figure.layout.yaxis.range = [4_700_000, 4_300_000]
    assert grid.x_range[1] - grid.x_range[0] == pytest.approx(400_000)


def test_left_gene_track_follows_y_axis(mcool_path, gene_bed_path):
    panels = {(0, 0): ContactPanel('a', mcool_path, show_genes=False, show_genes_left=True),
              (0, 1): ContactPanel('b', mcool_path)}
    grid = InteractiveContactGrid(panels, 'chr9:4000000-5000000', genes=gene_bed_path, markers=[4_500_000])
    assert set(grid._left_gene_axes) == {(0, 0)}
    assert set(grid._gene_axes) == {(0, 1)}
    lines = grid.figure.data[grid._left_gene_traces[(0, 0)]]
    assert len(lines.y) > 0
    assert any(annotation.textangle == 90 for annotation in grid.figure.layout.annotations)
    assert any(shape.y0 == 4_500_000 and shape.y1 == 4_500_000 for shape in grid.figure.layout.shapes)

    _, left_y_axis = grid._left_gene_axes[(0, 0)]
    grid.figure.layout[grid._layout_key(left_y_axis)].range = [4_300_000, 4_100_000]
    assert grid.y_range == (4_100_000, 4_300_000)
    assert grid.x_range[1] - grid.x_range[0] == pytest.approx(200_000)
    assert list(grid.figure.layout[grid._layout_key(left_y_axis)].range) == [4_300_000, 4_100_000]


def test_left_gene_track_sits_left_of_tick_labels(mcool_path, gene_bed_path):
    panels = {(0, 0): ContactPanel('a', mcool_path, show_genes_left=True),
              (0, 1): ContactPanel('b', mcool_path)}
    grid = InteractiveContactGrid(panels, 'chr9:4000000-5000000', genes=gene_bed_path, panel_size=300,
                                  gene_track_height=60)
    width = grid.figure.layout.width
    left_x_axis, left_y_axis = grid._left_gene_axes[(0, 0)]
    track_domain = grid.figure.layout[grid._layout_key(left_x_axis)].domain
    map_x_domain, map_y_domain = grid._panel_domains[(0, 0)]
    assert (track_domain[1] - track_domain[0]) * width == pytest.approx(60)
    assert track_domain[1] * width <= map_x_domain[0] * width - grid.LEFT_GUTTER
    assert list(grid.figure.layout[grid._layout_key(left_y_axis)].domain) == list(map_y_domain)
    for x_domain, y_domain in grid._panel_domains.values():
        assert (x_domain[1] - x_domain[0]) * width == pytest.approx(300)


def test_pack_labeled_genes_moves_or_drops_overlapping_labels():
    gene_starts = [0, 120, 260]
    gene_ends = [100, 220, 360]
    label_starts = [-50, 70, 230]
    label_ends = [150, 270, 390]
    rows, labeled = pack_labeled_genes(gene_starts, gene_ends, label_starts, label_ends, max_rows=2)
    assert rows == [0, 1, 0]
    assert labeled == [True, True, True]

    rows, labeled = pack_labeled_genes(gene_starts, gene_ends, label_starts, label_ends, max_rows=1)
    assert rows == [0, 0, 0]
    assert labeled == [True, False, True]


def test_zooming_out_never_overlaps_gene_labels(mcool_path, gene_bed_path):
    grid = InteractiveContactGrid({(0, 0): ContactPanel('a', mcool_path)}, 'chr9:4400000-4600000',
                                  genes=gene_bed_path, panel_size=300, gene_track_height=66)
    for view in [(4_400_000, 4_600_000), (4_000_000, 5_000_000), (3_000_000, 7_000_000)]:
        along, across, label_along, label_across, labels, n_rows = grid._gene_rows(view)
        assert n_rows <= 66 // grid.GENE_ROW_PIXELS
        base_pairs_per_pixel = (view[1] - view[0]) / grid.panel_size
        placed = sorted(zip(label_across, label_along, labels))
        for (row_a, center_a, text_a), (row_b, center_b, text_b) in zip(placed, placed[1:]):
            if row_a != row_b:
                continue
            half_widths = (len(text_a) + len(text_b)) * grid.LABEL_CHARACTER_PIXELS / 2 * base_pairs_per_pixel
            assert center_b - center_a >= half_widths


def test_split_matrix_matches_triu_tril():
    upper = np.arange(16, dtype=float).reshape(4, 4)
    lower = -np.arange(16, dtype=float).reshape(4, 4)
    starts = np.arange(0, 400, 100)
    expected = np.triu(upper) + np.tril(lower, -1)
    assert np.array_equal(split_matrix(upper, lower, starts, starts), expected)


def test_split_matrix_off_diagonal_window_uses_genomic_position():
    upper = np.ones((2, 3))
    lower = np.zeros((2, 3))
    row_starts = np.array([500, 600])
    column_starts = np.array([0, 100, 200])
    assert np.all(split_matrix(upper, lower, row_starts, column_starts) == 0)


def test_pick_resolution_restricted_to_candidates(mcool_path):
    multi_cooler = MultiResolutionCooler(mcool_path)
    assert multi_cooler.pick_resolution(500_000, max_bins=500, candidates=[20000, 40000]) == 20000


def test_grid_split_panel_combines_two_files(data_dir):
    upper_path = f"{data_dir}/cool_chr1_89000000_90400000_for_cmp_1.mcool"
    lower_path = f"{data_dir}/cool_chr1_89000000_90400000_for_cmp_2.mcool"
    region = 'chr1:89000000-90400000'
    split_grid = InteractiveContactGrid(
        {(0, 0): ContactPanel('split', upper_path, lower_path=lower_path, upper_label='one', lower_label='two')},
        region, log=False, max_bins=100)
    upper_grid = InteractiveContactGrid({(0, 0): ContactPanel('one', upper_path)}, region, log=False, max_bins=100)
    lower_grid = InteractiveContactGrid({(0, 0): ContactPanel('two', lower_path)}, region, log=False, max_bins=100)
    split = split_grid._matrices[(0, 0)]
    upper = upper_grid._matrices[(0, 0)]
    lower = lower_grid._matrices[(0, 0)]
    assert split.shape == upper.shape
    assert np.allclose(np.triu(split), np.triu(upper), equal_nan=True)
    assert np.allclose(np.tril(split, -1), np.tril(lower, -1), equal_nan=True)
    assert 'upper: one' in split_grid.figure.layout.annotations[0].text
    assert 'below diagonal: two' in split_grid.figure.data[0].hovertemplate

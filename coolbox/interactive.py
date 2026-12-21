"""
Interactive, zoomable contact-map grids for Jupyter.

Each zoom or pan re-reads only the visible window from the ``.mcool`` at the finest
resolution that keeps the view under ``max_bins`` bins per axis, so a 100 kb overview and
a 1 kb close-up are both drawn at a sensible resolution. Data travel over the kernel's
widget connection (plotly ``FigureWidget``), so no extra server port is needed.

example:

``` Python
from coolbox.interactive import ContactPanel, InteractiveContactGrid

panels = {
    (0, 0): ContactPanel("DHSC nc14", "DHSC_nc14_merged_noNorm.mcool", balance=False),
    (0, 1): ContactPanel("MicroC nc14", "MICROC_nc14_merged_ICEnorm.mcool", balance=True),
}
grid = InteractiveContactGrid(panels, "chr2L:1,000,000-1,200,000", genes="genes.bed")
grid.show()
```
"""
import asyncio
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cooler
import numpy as np
import pandas as pd

from coolbox.utilities.genome import GenomeRange

GridPosition = Tuple[int, int]
Window = Tuple[str, int, int]
REGION_PATTERN = re.compile(r'^\s*[^:\s]+:[\d,]+-[\d,]+\s*$')


@dataclass
class ContactPanel:
    """
    One contact map in the grid.

    Parameters
    ----------
    label : str
        Panel title.
    path : str
        Path to a multi-resolution ``.mcool`` (or a single-resolution ``.cool``).
    balance : bool
        Use the cooler's ``weight`` column.
    per_billion : bool
        Scale values to contacts per billion total contacts, so raw maps of different
        sequencing depth share a color scale.
    show_genes : bool
        Draw the gene annotation track under this panel (when the grid has genes).
    show_genes_left : bool
        Draw a vertical gene annotation track left of this panel, following its y-axis.
    lower_path : str, optional
        Makes this a split map: ``path`` fills the upper triangle and the diagonal,
        ``lower_path`` the lower triangle. Both are read at the same resolution, with the
        same ``balance`` and ``per_billion`` settings (each scaled by its own total).
    upper_label, lower_label : str
        Names of the two halves of a split map, shown under the title.
    """
    label: str
    path: str
    balance: bool = False
    per_billion: bool = False
    show_genes: bool = True
    show_genes_left: bool = False
    lower_path: Optional[str] = None
    upper_label: str = 'upper'
    lower_label: str = 'lower'


class MultiResolutionCooler:
    """Resolution discovery and windowed matrix fetching for one ``.mcool`` or ``.cool``."""

    def __init__(self, path: str):
        self.path = path
        if '::' in path:
            group_uris = [path]
        else:
            group_uris = [f"{path}::{group}" for group in cooler.fileops.list_coolers(path)]
        self._coolers: Dict[int, cooler.Cooler] = {}
        for uri in group_uris:
            group_cooler = cooler.Cooler(uri)
            self._coolers[int(group_cooler.binsize)] = group_cooler
        self.resolutions = sorted(self._coolers)
        finest_cooler = self._coolers[self.resolutions[0]]
        self.chromsizes = finest_cooler.chromsizes
        self.total_contacts = finest_cooler.info.get('sum')

    def pick_resolution(self, span: int, max_bins: int, min_resolution: int = 0,
                        candidates: Optional[Sequence[int]] = None) -> int:
        """
        Finest resolution that shows ``span`` bp in at most ``max_bins`` bins and is no finer
        than ``min_resolution`` bp (rounded up to the next available resolution).
        ``candidates`` restricts the choice, e.g. to resolutions another file also has.
        """
        available = sorted(candidates) if candidates is not None else self.resolutions
        allowed = [resolution for resolution in available if resolution >= min_resolution]
        if not allowed:
            allowed = [available[-1]]
        for resolution in allowed:
            if span / resolution <= max_bins:
                return resolution
        return allowed[-1]

    def chrom_name(self, chrom: str) -> str:
        """Resolve ``chrom`` against this file's names, tolerating a missing or extra 'chr'."""
        if chrom in self.chromsizes.index:
            return chrom
        alias = chrom[3:] if chrom.startswith('chr') else f"chr{chrom}"
        if alias in self.chromsizes.index:
            return alias
        raise KeyError(f"Chromosome {chrom} not found in {self.path}")

    def fetch(self, row_window: Window, column_window: Window, resolution: int,
              balance: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fetch the matrix between two windows.

        Returns
        -------
        matrix : np.ndarray
            Rows follow ``row_window``, columns follow ``column_window``.
        row_starts, column_starts : np.ndarray
            Genomic start coordinate of each row and column bin.
        """
        group_cooler = self._coolers[resolution]
        row_region = self._snap(row_window, resolution)
        column_region = self._snap(column_window, resolution)
        matrix = group_cooler.matrix(balance=balance, sparse=False).fetch(row_region, column_region)
        row_starts = np.arange(row_region[1], row_region[2], resolution)[:matrix.shape[0]]
        column_starts = np.arange(column_region[1], column_region[2], resolution)[:matrix.shape[1]]
        return np.asarray(matrix, dtype=float), row_starts, column_starts

    def _snap(self, window: Window, resolution: int) -> Window:
        chrom, start, end = window
        chrom = self.chrom_name(chrom)
        chrom_length = int(self.chromsizes[chrom])
        start = max(0, min(int(start), chrom_length - 1)) // resolution * resolution
        end = min(chrom_length, max(int(end), start + resolution))
        return chrom, start, end


def prepare_matrix(matrix: np.ndarray, row_starts: np.ndarray, column_starts: np.ndarray,
                   exclude_diagonal: Optional[int], log: bool) -> np.ndarray:
    """
    Mask contacts closer than ``exclude_diagonal`` bp (inclusive) and optionally log10-transform.

    Masking uses genomic distance rather than bin offset so it works for off-diagonal
    windows and stays consistent across resolutions.
    """
    prepared = np.array(matrix, dtype=float)
    if exclude_diagonal is not None:
        distances = np.abs(row_starts[:, None] - column_starts[None, :])
        prepared[distances <= exclude_diagonal] = np.nan
    if log:
        prepared[prepared <= 0] = np.nan
        prepared = np.log10(prepared)
    return prepared


def split_matrix(upper: np.ndarray, lower: np.ndarray, row_starts: np.ndarray,
                 column_starts: np.ndarray) -> np.ndarray:
    """
    Upper triangle and diagonal from ``upper``, lower triangle from ``lower``.

    Triangles are decided by genomic position (column at or after row is upper), the same
    split as ``np.triu(upper) + np.tril(lower, -1)`` but valid for off-diagonal windows too.
    """
    is_upper = column_starts[None, :] >= row_starts[:, None]
    return np.where(is_upper, upper, lower)


def color_limits(matrices: Sequence[np.ndarray], percentile: float,
                 vmin: Optional[float], vmax: Optional[float]) -> Tuple[float, float]:
    """Color range over all finite values: minimum to ``percentile``, unless fixed by ``vmin``/``vmax``."""
    finite_values = np.concatenate([matrix[np.isfinite(matrix)] for matrix in matrices]) \
        if matrices else np.array([])
    if finite_values.size == 0:
        return (vmin if vmin is not None else 0.0, vmax if vmax is not None else 1.0)
    low = vmin if vmin is not None else float(np.min(finite_values))
    high = vmax if vmax is not None else float(np.percentile(finite_values, percentile))
    if high <= low:
        high = low + 1e-9
    return low, high


def read_gene_annotations(genes: Union[str, pd.DataFrame]) -> pd.DataFrame:
    """Gene table with columns chrom, start, end, name, strand, from a BED path or a DataFrame."""
    if isinstance(genes, str):
        table = pd.read_csv(genes, sep='\t', header=None, comment='#')
        column_names = ['chrom', 'start', 'end', 'name', 'score', 'strand']
        table = table.iloc[:, :len(column_names)]
        table.columns = column_names[:table.shape[1]]
    else:
        table = genes.rename(columns={'gene': 'name'})
    if 'name' not in table.columns:
        table['name'] = ''
    if 'strand' not in table.columns:
        table['strand'] = '.'
    return table[['chrom', 'start', 'end', 'name', 'strand']].reset_index(drop=True)


def pack_genes(genes: pd.DataFrame) -> List[int]:
    """Greedy row assignment so overlapping genes are drawn on separate lines."""
    row_ends: List[int] = []
    rows = []
    for start, end in zip(genes['start'], genes['end']):
        for row_index, row_end in enumerate(row_ends):
            if start > row_end:
                row_ends[row_index] = end
                rows.append(row_index)
                break
        else:
            row_ends.append(end)
            rows.append(len(row_ends) - 1)
    return rows


def pack_labeled_genes(gene_starts: Sequence[float], gene_ends: Sequence[float],
                       label_starts: Sequence[float], label_ends: Sequence[float],
                       max_rows: int) -> Tuple[List[int], List[bool]]:
    """
    Assign genes to at most ``max_rows`` rows so that no labels overlap.

    Each gene goes on the first row where its body and label both fit. Failing that, it goes
    on the first row where its body alone fits, unlabeled; failing that, on the row whose
    occupant ends earliest, unlabeled.

    Returns the row and whether to show the label, for each gene in input order.
    """
    extent_starts = np.minimum(gene_starts, label_starts)
    extent_ends = np.maximum(gene_ends, label_ends)
    rows = [0] * len(extent_starts)
    labeled = [False] * len(extent_starts)
    row_ends: List[float] = []
    for index in np.argsort(extent_starts, kind='stable'):
        row = next((row for row, row_end in enumerate(row_ends) if row_end < extent_starts[index]), None)
        if row is None and len(row_ends) < max_rows:
            row_ends.append(-np.inf)
            row = len(row_ends) - 1
        if row is not None:
            row_ends[row] = extent_ends[index]
            labeled[index] = True
        else:
            row = next((row for row, row_end in enumerate(row_ends) if row_end < gene_starts[index]), None)
            if row is None:
                row = int(np.argmin(row_ends))
            row_ends[row] = max(row_ends[row], gene_ends[index])
        rows[index] = row
    return rows, labeled


class InteractiveContactGrid:
    """
    A grid of linked, zoomable contact maps.

    The figure is laid out in pixels: each map is ``panel_size`` x ``panel_size`` pixels and
    the gutters for tick labels, titles, colorbars and gene tracks are added around it, so
    the total figure size follows from ``panel_size`` and the grid shape.

    Parameters
    ----------
    panels : dict
        ``{(row, column): ContactPanel}``.
    region : str
        Initial region (``"chr2L:1,000,000-1,200,000"``) or gene name (needs ``genes``).
    genes : str or pd.DataFrame, optional
        Gene annotation BED (or table); drawn under every panel whose ``show_genes`` is True
        and left of every panel whose ``show_genes_left`` is True, and used to look up gene
        names typed in the region box.
    markers : list of int, optional
        Positions drawn as vertical dashed lines. Defaults to the gene's boundaries when
        ``region`` is a gene name.
    max_bins : int
        Upper bound on bins per axis; sets the resolution chosen at each zoom level.
    min_resolution : int
        Finest resolution (bp) ever fetched; zooming further keeps this resolution.
    gene_flank : int
        Flank (bp) added on each side of a gene when jumping to it by name.
    log : bool
        Show log10 values.
    exclude_diagonal : int, optional
        Mask contacts within this many bp of the diagonal; None disables masking.
    color_percentile : float
        Upper color limit percentile when ``vmax`` is not fixed.
    vmin, vmax : float, optional
        Fixed color limits (in log10 units when ``log`` is True).
    shared_color : bool
        One color scale for all panels; otherwise each panel scales separately.
    rescale_on_zoom : bool
        Recompute automatic color limits after each zoom. Bin counts change with
        resolution, so fixed automatic limits drift out of range when zooming far.
    colorscale : str or list
        Any plotly colorscale.
    panel_size : int
        Width and height in pixels of each contact map.
    gene_track_height : int
        Thickness in pixels of each gene track (height below a map, width left of it).
    lock_aspect : bool
        Keep the x and y spans equal (square pixels). A zoom that changes only one axis
        (scrolling over tick labels or a gene track) is applied to the other axis too.
    padding : float
        Fraction of the view fetched beyond each edge, so short pans need no refetch.
    """

    LEFT_GUTTER = 85
    TITLE_HEIGHT = 28
    TICK_HEIGHT = 30
    GENE_GAP = 4
    PANEL_GAP = 25
    COLORBAR_GUTTER = 95
    GENE_ROW_PIXELS = 22
    LABEL_CHARACTER_PIXELS = 6.5
    LABEL_MARGIN_PIXELS = 8

    def __init__(self, panels: Dict[GridPosition, ContactPanel], region: str,
                 genes: Optional[Union[str, pd.DataFrame]] = None,
                 markers: Optional[Sequence[int]] = None,
                 max_bins: int = 500, min_resolution: int = 0, gene_flank: int = 50_000,
                 log: bool = True,
                 exclude_diagonal: Optional[int] = None,
                 color_percentile: float = 99.5,
                 vmin: Optional[float] = None, vmax: Optional[float] = None,
                 shared_color: bool = True, rescale_on_zoom: bool = True,
                 colorscale: Union[str, list] = 'Reds',
                 panel_size: int = 450, gene_track_height: int = 80,
                 lock_aspect: bool = True, padding: float = 0.25,
                 refresh_delay: float = 0.15):
        if not panels:
            raise ValueError("panels must contain at least one ContactPanel")
        self.panels = dict(sorted(panels.items()))
        self.max_bins = max_bins
        self.min_resolution = min_resolution
        self.gene_flank = gene_flank
        self.log = log
        self.exclude_diagonal = exclude_diagonal
        self.color_percentile = color_percentile
        self.vmin = vmin
        self.vmax = vmax
        self.shared_color = shared_color
        self.rescale_on_zoom = rescale_on_zoom
        self.colorscale = colorscale
        self.panel_size = panel_size
        self.gene_track_height = gene_track_height
        self.lock_aspect = lock_aspect
        self.padding = padding
        self.refresh_delay = refresh_delay
        self.genes = read_gene_annotations(genes) if genes is not None else None

        self.coolers = {position: MultiResolutionCooler(panel.path)
                        for position, panel in self.panels.items()}
        self.lower_coolers = {position: MultiResolutionCooler(panel.lower_path)
                              for position, panel in self.panels.items() if panel.lower_path is not None}
        self._split_resolutions: Dict[GridPosition, List[int]] = {}
        for position, lower_cooler in self.lower_coolers.items():
            shared = sorted(set(self.coolers[position].resolutions) & set(lower_cooler.resolutions))
            if not shared:
                panel = self.panels[position]
                raise ValueError(f"{panel.path} and {panel.lower_path} share no resolution")
            self._split_resolutions[position] = shared
        self.n_rows = max(row for row, _ in self.panels) + 1
        self.n_columns = max(column for _, column in self.panels) + 1

        chrom, start, end, gene_bounds = self._resolve_target(region)
        self.home_region: Window = (chrom, start, end)
        self.chrom = chrom
        self.x_range: Tuple[float, float] = (start, end)
        self.y_range: Tuple[float, float] = (start, end)
        if markers is not None:
            self.markers = list(markers)
        else:
            self.markers = list(gene_bounds) if gene_bounds is not None else []
        self.resolution: Optional[int] = None
        self._fetched_windows: Dict[GridPosition, Tuple[Window, Window, int]] = {}
        self._matrices: Dict[GridPosition, np.ndarray] = {}
        self._pending_x: Optional[Tuple[float, float]] = None
        self._pending_y: Optional[Tuple[float, float]] = None
        self._refresh_handle: Optional[asyncio.TimerHandle] = None
        self._suppress_events = False

        self.figure = self._build_figure()
        self.controls = self._build_controls()
        self.refresh(force=True)

    def show(self):
        """Display the controls and the figure in the notebook."""
        from IPython.display import display
        import ipywidgets
        display(ipywidgets.VBox([self.controls, self.figure]))

    def goto(self, target: str):
        """
        Jump to a region (``"chr2L:1,000,000-1,200,000"``) or a gene name and redraw.
        A gene is shown with ``gene_flank`` on each side and its boundaries become the markers.
        """
        chrom, start, end, gene_bounds = self._resolve_target(target)
        self.chrom = chrom
        self.x_range = (start, end)
        self.y_range = (start, end)
        if gene_bounds is not None:
            self.set_markers(list(gene_bounds))
        self._set_axis_ranges()
        self.refresh(force=True)

    def reset(self):
        """Return to the initial region."""
        chrom, start, end = self.home_region
        self.goto(f"{chrom}:{start}-{end}")

    def find_gene(self, name: str) -> Window:
        """Span of all annotation rows for gene ``name`` (exact match first, then case-insensitive)."""
        if self.genes is None:
            raise ValueError("Searching by gene name needs a gene annotation (genes=...)")
        matches = self.genes[self.genes['name'] == name]
        if matches.empty:
            matches = self.genes[self.genes['name'].astype(str).str.lower() == name.lower()]
        if matches.empty:
            raise ValueError(f"Gene '{name}' not found in the annotation")
        chrom = matches['chrom'].iloc[0]
        on_chrom = matches[matches['chrom'] == chrom]
        return chrom, int(on_chrom['start'].min()), int(on_chrom['end'].max())

    def set_markers(self, positions: Sequence[int]):
        """Replace the vertical dashed marker lines."""
        self.markers = list(positions)
        shapes = []
        for x_axis, y_axis in list(self._heatmap_axes.values()) + list(self._gene_axes.values()):
            for position in self.markers:
                shapes.append({'type': 'line', 'x0': position, 'x1': position, 'y0': 0, 'y1': 1,
                               'xref': x_axis, 'yref': f"{y_axis} domain",
                               'line': {'color': 'black', 'width': 1, 'dash': 'dash'}})
        for x_axis, y_axis in self._left_gene_axes.values():
            for position in self.markers:
                shapes.append({'type': 'line', 'y0': position, 'y1': position, 'x0': 0, 'x1': 1,
                               'yref': y_axis, 'xref': f"{x_axis} domain",
                               'line': {'color': 'black', 'width': 1, 'dash': 'dash'}})
        self.figure.layout.shapes = shapes

    def set_color_range(self, vmin: Optional[float], vmax: Optional[float]):
        """Fix the color limits (None restores automatic limits) and redraw colors."""
        self.vmin = vmin
        self.vmax = vmax
        self._apply_colors()

    def set_panel_size(self, panel_size: int, gene_track_height: Optional[int] = None):
        """Resize every map to ``panel_size`` pixels (and optionally the gene tracks)."""
        self.panel_size = panel_size
        if gene_track_height is not None:
            self.gene_track_height = gene_track_height
        with self.figure.batch_update():
            self._apply_layout()
            self._apply_colors()

    def refresh(self, force: bool = False):
        """Refetch every panel whose fetched window no longer covers the view at the right resolution."""
        x_span = self.x_range[1] - self.x_range[0]
        y_span = self.y_range[1] - self.y_range[0]
        x_pad = x_span * self.padding
        y_pad = y_span * self.padding
        column_window: Window = (self.chrom, int(self.x_range[0] - x_pad), int(self.x_range[1] + x_pad))
        row_window: Window = (self.chrom, int(self.y_range[0] - y_pad), int(self.y_range[1] + y_pad))
        fetch_span = max(column_window[2] - column_window[1], row_window[2] - row_window[1])

        changed = False
        with self.figure.batch_update():
            for trace_index, (position, panel) in enumerate(self.panels.items()):
                resolution = self.coolers[position].pick_resolution(
                    fetch_span, self.max_bins, self.min_resolution, self._split_resolutions.get(position))
                if not force and self._covers(position, resolution):
                    continue
                matrix, row_starts, column_starts = self._fetch_scaled(
                    self.coolers[position], panel, row_window, column_window, resolution)
                if position in self.lower_coolers:
                    lower_matrix, _, _ = self._fetch_scaled(
                        self.lower_coolers[position], panel, row_window, column_window, resolution)
                    matrix = split_matrix(matrix, lower_matrix, row_starts, column_starts)
                prepared = prepare_matrix(matrix, row_starts, column_starts, self.exclude_diagonal, self.log)
                self._matrices[position] = prepared
                heatmap = self.figure.data[trace_index]
                heatmap.z = prepared.astype(np.float32)
                heatmap.x = column_starts + resolution / 2
                heatmap.y = row_starts + resolution / 2
                self._fetched_windows[position] = (row_window, column_window, resolution)
                self.resolution = resolution
                changed = True
            if force or (changed and self.rescale_on_zoom):
                self._apply_colors()
            # Label widths in bp scale with the zoom, so genes are repacked even without a refetch.
            self._draw_genes()
        self._update_status()

    @staticmethod
    def _hover_name(panel: ContactPanel) -> str:
        if panel.lower_path is None:
            return panel.label
        return f"{panel.label}<br>above diagonal: {panel.upper_label}<br>below diagonal: {panel.lower_label}"

    @staticmethod
    def _fetch_scaled(multi_cooler: MultiResolutionCooler, panel: ContactPanel, row_window: Window,
                      column_window: Window, resolution: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        matrix, row_starts, column_starts = multi_cooler.fetch(row_window, column_window, resolution, panel.balance)
        if panel.per_billion:
            if not multi_cooler.total_contacts:
                raise ValueError(f"{multi_cooler.path} has no total contact count in its metadata")
            matrix = matrix * (1e9 / multi_cooler.total_contacts)
        return matrix, row_starts, column_starts

    def _resolve_target(self, target: str) -> Tuple[str, int, int, Optional[Tuple[int, int]]]:
        """Region or gene name -> (chrom, start, end, gene boundaries or None)."""
        if REGION_PATTERN.match(target):
            genome_range = GenomeRange(target.strip())
            return genome_range.chrom, genome_range.start, genome_range.end, None
        chrom, gene_start, gene_end = self.find_gene(target.strip())
        start = max(0, gene_start - self.gene_flank)
        return chrom, start, gene_end + self.gene_flank, (gene_start, gene_end)

    def _covers(self, position: GridPosition, resolution: int) -> bool:
        fetched = self._fetched_windows.get(position)
        if fetched is None:
            return False
        row_window, column_window, fetched_resolution = fetched
        return (fetched_resolution == resolution
                and column_window[0] == self.chrom
                and column_window[1] <= self.x_range[0] and self.x_range[1] <= column_window[2]
                and row_window[1] <= self.y_range[0] and self.y_range[1] <= row_window[2])

    @staticmethod
    def _axis_names(index: int) -> Tuple[str, str]:
        suffix = '' if index == 1 else str(index)
        return f"x{suffix}", f"y{suffix}"

    @staticmethod
    def _layout_key(axis_name: str) -> str:
        return axis_name.replace('x', 'xaxis', 1) if axis_name.startswith('x') \
            else axis_name.replace('y', 'yaxis', 1)

    def _build_figure(self):
        import plotly.graph_objects as go

        figure = go.FigureWidget()
        self.figure = figure
        axis_index = 0
        self._heatmap_axes: Dict[GridPosition, Tuple[str, str]] = {}
        for position, panel in self.panels.items():
            axis_index += 1
            x_axis, y_axis = self._axis_names(axis_index)
            figure.add_trace(go.Heatmap(
                z=[[np.nan]], colorscale=self.colorscale, name=panel.label, xaxis=x_axis, yaxis=y_axis,
                hovertemplate='x: %{x:,.0f}<br>y: %{y:,.0f}<br>value: %{z:.3g}<extra>'
                              + self._hover_name(panel) + '</extra>',
            ))
            self._heatmap_axes[position] = (x_axis, y_axis)

        self._gene_axes: Dict[GridPosition, Tuple[str, str]] = {}
        self._gene_traces: Dict[GridPosition, Tuple[int, int]] = {}
        self._left_gene_axes: Dict[GridPosition, Tuple[str, str]] = {}
        self._left_gene_traces: Dict[GridPosition, int] = {}
        if self.genes is not None:
            for position, panel in self.panels.items():
                if not panel.show_genes:
                    continue
                axis_index += 1
                x_axis, y_axis = self._axis_names(axis_index)
                figure.add_trace(go.Scatter(x=[], y=[], mode='lines', hoverinfo='skip', showlegend=False,
                                            xaxis=x_axis, yaxis=y_axis))
                figure.add_trace(go.Scatter(x=[], y=[], mode='text', hoverinfo='skip', showlegend=False,
                                            textfont={'size': 10}, xaxis=x_axis, yaxis=y_axis))
                self._gene_axes[position] = (x_axis, y_axis)
                self._gene_traces[position] = (len(figure.data) - 2, len(figure.data) - 1)
            for position, panel in self.panels.items():
                if not panel.show_genes_left:
                    continue
                axis_index += 1
                x_axis, y_axis = self._axis_names(axis_index)
                # Scatter text cannot be rotated, so left-track labels are drawn as annotations.
                figure.add_trace(go.Scatter(x=[], y=[], mode='lines', hoverinfo='skip', showlegend=False,
                                            xaxis=x_axis, yaxis=y_axis))
                self._left_gene_axes[position] = (x_axis, y_axis)
                self._left_gene_traces[position] = len(figure.data) - 1
        self._title_annotations: List[dict] = []
        self._left_label_annotations: List[dict] = []

        anchor_x, anchor_y = self._heatmap_axes[next(iter(self.panels))]
        axis_style = {'showgrid': False, 'zeroline': False, 'tickformat': ',.0f',
                      'tickfont': {'size': 10}, 'automargin': False}
        for x_axis, y_axis in self._heatmap_axes.values():
            figure.layout[self._layout_key(x_axis)] = dict(
                anchor=y_axis, matches=None if x_axis == anchor_x else anchor_x, **axis_style)
            figure.layout[self._layout_key(y_axis)] = dict(
                anchor=x_axis, matches=None if y_axis == anchor_y else anchor_y, autorange=False, **axis_style)
        for x_axis, y_axis in self._gene_axes.values():
            figure.layout[self._layout_key(x_axis)] = dict(
                anchor=y_axis, matches=anchor_x, showticklabels=False, ticks='', **axis_style)
            figure.layout[self._layout_key(y_axis)] = dict(anchor=x_axis, visible=False, fixedrange=True)
        for x_axis, y_axis in self._left_gene_axes.values():
            figure.layout[self._layout_key(x_axis)] = dict(anchor=y_axis, visible=False, fixedrange=True)
            figure.layout[self._layout_key(y_axis)] = dict(
                anchor=x_axis, matches=anchor_y, autorange=False, showticklabels=False, ticks='', **axis_style)

        figure.update_layout(dragmode='pan', plot_bgcolor='white', autosize=False,
                             margin={'l': 0, 'r': 0, 't': 0, 'b': 0}, uirevision='contact-grid')
        figure._config = {'scrollZoom': True, 'displaylogo': False, 'doubleClick': False}

        self._apply_layout()
        self.set_markers(self.markers)
        self._set_axis_ranges()
        for x_axis, _ in list(self._heatmap_axes.values()) + list(self._gene_axes.values()):
            figure.layout[self._layout_key(x_axis)].on_change(self._on_x_change, 'range')
        for _, y_axis in list(self._heatmap_axes.values()) + list(self._left_gene_axes.values()):
            figure.layout[self._layout_key(y_axis)].on_change(self._on_y_change, 'range')
        return figure

    def _apply_layout(self):
        """Place every axis by pixel arithmetic so maps stay exactly ``panel_size`` square."""
        colorbar_gutter = self.PANEL_GAP if self.shared_color else self.COLORBAR_GUTTER
        columns_with_left_genes = {column for _, column in self._left_gene_axes}
        left_track_widths = [self.gene_track_height + self.GENE_GAP if column in columns_with_left_genes else 0
                             for column in range(self.n_columns)]
        column_widths = [left_track_width + self.LEFT_GUTTER + self.panel_size + colorbar_gutter
                         for left_track_width in left_track_widths]
        column_lefts = np.concatenate([[0], np.cumsum(column_widths)[:-1]])
        rows_with_genes = {row for row, _ in self._gene_axes}
        # Split maps get a second title line naming the two halves.
        title_height = self.TITLE_HEIGHT + (16 if self.lower_coolers else 0)
        row_heights = [title_height + self.panel_size + self.TICK_HEIGHT
                       + (self.gene_track_height + self.GENE_GAP if row in rows_with_genes else 0)
                       for row in range(self.n_rows)]
        width = sum(column_widths) + (self.COLORBAR_GUTTER if self.shared_color else 0)
        height = sum(row_heights)
        row_tops = np.concatenate([[0], np.cumsum(row_heights)[:-1]])

        def horizontal(left: float, size: float) -> List[float]:
            return [left / width, (left + size) / width]

        def vertical(top: float, size: float) -> List[float]:
            return [1 - (top + size) / height, 1 - top / height]

        self._panel_domains: Dict[GridPosition, Tuple[List[float], List[float]]] = {}
        annotations = []
        for position, (x_axis, y_axis) in self._heatmap_axes.items():
            row, column = position
            left = column_lefts[column] + left_track_widths[column] + self.LEFT_GUTTER
            top = row_tops[row] + title_height
            x_domain = horizontal(left, self.panel_size)
            y_domain = vertical(top, self.panel_size)
            self.figure.layout[self._layout_key(x_axis)].domain = x_domain
            self.figure.layout[self._layout_key(y_axis)].domain = y_domain
            self._panel_domains[position] = (x_domain, y_domain)
            panel = self.panels[position]
            title = f"<b>{panel.label}</b>"
            if panel.lower_path is not None:
                title += f"<br><span style='font-size:11px'>upper: {panel.upper_label} · lower: {panel.lower_label}</span>"
            annotations.append({'text': title, 'showarrow': False,
                                'xref': 'paper', 'yref': 'paper', 'x': (x_domain[0] + x_domain[1]) / 2,
                                'y': y_domain[1] + 4 / height, 'xanchor': 'center', 'yanchor': 'bottom',
                                'font': {'size': 13}})
            if position in self._gene_axes:
                gene_x_axis, gene_y_axis = self._gene_axes[position]
                gene_top = top + self.panel_size + self.TICK_HEIGHT + self.GENE_GAP
                self.figure.layout[self._layout_key(gene_x_axis)].domain = x_domain
                self.figure.layout[self._layout_key(gene_y_axis)].domain = vertical(gene_top, self.gene_track_height)
            if position in self._left_gene_axes:
                gene_x_axis, gene_y_axis = self._left_gene_axes[position]
                gene_left = column_lefts[column]
                self.figure.layout[self._layout_key(gene_x_axis)].domain = horizontal(gene_left, self.gene_track_height)
                self.figure.layout[self._layout_key(gene_y_axis)].domain = y_domain
        self._title_annotations = annotations
        self.figure.layout.annotations = self._title_annotations + self._left_label_annotations
        self.figure.update_layout(width=int(width), height=int(height))
        self._figure_width = width

    def _build_controls(self):
        import ipywidgets
        region_box = ipywidgets.Text(value=f"{self.chrom}:{int(self.x_range[0])}-{int(self.x_range[1])}",
                                     description='Region', placeholder='chr2L:1,000,000-1,200,000 or gene',
                                     layout={'width': '340px'})
        go_button = ipywidgets.Button(description='Go', layout={'width': '60px'})
        reset_button = ipywidgets.Button(description='Reset', layout={'width': '70px'})
        diagonal_button = ipywidgets.Button(description='Diagonal', layout={'width': '80px'},
                                            tooltip='Snap the y range to the x range')
        self._status = ipywidgets.HTML()
        self._region_box = region_box
        go_button.on_click(lambda _: self._go_from_box())
        reset_button.on_click(lambda _: self.reset())
        diagonal_button.on_click(lambda _: self._snap_to_diagonal())
        return ipywidgets.HBox([region_box, go_button, reset_button, diagonal_button, self._status])

    def _go_from_box(self):
        try:
            self.goto(self._region_box.value)
        except (KeyError, ValueError) as error:
            message = error.args[0] if error.args else str(error)
            self._status.value = f"<span style='color:#b00020'>{message}</span>"

    def _snap_to_diagonal(self):
        self.y_range = self.x_range
        self._set_axis_ranges()
        self.refresh()

    def _set_axis_ranges(self):
        self._suppress_events = True
        try:
            with self.figure.batch_update():
                for x_axis, y_axis in self._heatmap_axes.values():
                    self.figure.layout[self._layout_key(x_axis)].range = list(self.x_range)
                    self.figure.layout[self._layout_key(y_axis)].range = [self.y_range[1], self.y_range[0]]
                for x_axis, _ in self._gene_axes.values():
                    self.figure.layout[self._layout_key(x_axis)].range = list(self.x_range)
                for _, y_axis in self._left_gene_axes.values():
                    self.figure.layout[self._layout_key(y_axis)].range = [self.y_range[1], self.y_range[0]]
        finally:
            self._suppress_events = False

    def _on_x_change(self, _axis, new_range):
        if self._suppress_events or new_range is None:
            return
        self._pending_x = (min(new_range), max(new_range))
        self._schedule_refresh()

    def _on_y_change(self, _axis, new_range):
        if self._suppress_events or new_range is None:
            return
        self._pending_y = (min(new_range), max(new_range))
        self._schedule_refresh()

    def _schedule_refresh(self):
        # Scroll-zoom emits one event per wheel tick; collapse a burst into a single fetch.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._on_view_change()
            return
        if self._refresh_handle is not None:
            self._refresh_handle.cancel()
        self._refresh_handle = loop.call_later(self.refresh_delay, self._on_view_change)

    def _on_view_change(self):
        self._apply_pending_ranges()
        self.refresh()

    def _apply_pending_ranges(self):
        """Take the user's new ranges, and with ``lock_aspect`` make both axes span the same length."""
        pending_x, pending_y = self._pending_x, self._pending_y
        self._pending_x = None
        self._pending_y = None
        if pending_x is not None:
            self.x_range = pending_x
        if pending_y is not None:
            self.y_range = pending_y
        if not self.lock_aspect:
            return
        x_span = self.x_range[1] - self.x_range[0]
        y_span = self.y_range[1] - self.y_range[0]
        if abs(x_span - y_span) <= 1e-6 * max(x_span, y_span):
            return
        if pending_y is None:
            target_span = x_span
        elif pending_x is None:
            target_span = y_span
        else:
            target_span = max(x_span, y_span)
        x_center = (self.x_range[0] + self.x_range[1]) / 2
        y_center = (self.y_range[0] + self.y_range[1]) / 2
        self.x_range = (x_center - target_span / 2, x_center + target_span / 2)
        self.y_range = (y_center - target_span / 2, y_center + target_span / 2)
        self._set_axis_ranges()

    def _apply_colors(self):
        heatmaps = list(self.figure.data[:len(self.panels)])
        # Trace values set inside batch_update are not readable until the batch ends.
        matrices = [self._matrices.get(position, np.array([[np.nan]])) for position in self.panels]
        with self.figure.batch_update():
            if self.shared_color:
                low, high = color_limits(matrices, self.color_percentile, self.vmin, self.vmax)
                for index, heatmap in enumerate(heatmaps):
                    heatmap.update(zmin=low, zmax=high, showscale=index == 0,
                                   colorbar=self._colorbar(None))
            else:
                for heatmap, matrix, position in zip(heatmaps, matrices, self.panels):
                    low, high = color_limits([matrix], self.color_percentile, self.vmin, self.vmax)
                    heatmap.update(zmin=low, zmax=high, showscale=True, colorbar=self._colorbar(position))

    def _colorbar(self, position: Optional[GridPosition]) -> dict:
        """Shared colorbar at the right edge, or one in the gutter right of ``position``'s map."""
        title = {'text': 'log10' if self.log else '', 'side': 'right'}
        if position is None:
            left = self._figure_width - self.COLORBAR_GUTTER + 10
            return {'title': title, 'thickness': 12, 'x': left / self._figure_width, 'xanchor': 'left',
                    'y': 0.5, 'len': 0.6, 'tickfont': {'size': 10}}
        x_domain, y_domain = self._panel_domains[position]
        return {'title': title, 'thickness': 12, 'x': x_domain[1] + 8 / self._figure_width, 'xanchor': 'left',
                'y': (y_domain[0] + y_domain[1]) / 2, 'yanchor': 'middle', 'len': y_domain[1] - y_domain[0],
                'tickfont': {'size': 10}}

    def _gene_rows(self, genomic_range: Tuple[float, float]):
        """
        Genes overlapping ``genomic_range`` (plus padding), packed into rows.

        Returns segment coordinates along the genome and across rows (None-separated, for a
        single line trace), label positions and texts, and the number of rows.
        """
        span = genomic_range[1] - genomic_range[0]
        view_start = genomic_range[0] - span * self.padding
        view_end = genomic_range[1] + span * self.padding
        chrom_aliases = {self.chrom, self.chrom[3:] if self.chrom.startswith('chr') else f"chr{self.chrom}"}
        visible = self.genes[self.genes['chrom'].isin(chrom_aliases)
                             & (self.genes['end'] > view_start) & (self.genes['start'] < view_end)]
        visible = visible.sort_values('start')
        arrows = {'+': ' →', '-': '← '}
        texts = [f"{arrows.get(strand, '')}{name}" if strand == '-' else f"{name}{arrows.get(strand, '')}"
                 for name, strand in zip(visible['name'], visible['strand'])]
        centers = (np.maximum(visible['start'], view_start) + np.minimum(visible['end'], view_end)) / 2
        base_pairs_per_pixel = span / self.panel_size
        half_label_widths = np.array([(len(text) * self.LABEL_CHARACTER_PIXELS + self.LABEL_MARGIN_PIXELS) / 2
                                      for text in texts]) * base_pairs_per_pixel
        max_rows = max(1, self.gene_track_height // self.GENE_ROW_PIXELS)
        rows, labeled = pack_labeled_genes(visible['start'].to_numpy(), visible['end'].to_numpy(),
                                           (centers - half_label_widths).to_numpy(),
                                           (centers + half_label_widths).to_numpy(), max_rows)
        along: List[Optional[float]] = []
        across: List[Optional[float]] = []
        label_along, label_across, labels = [], [], []
        for start, end, center, text, row, show_label in zip(visible['start'], visible['end'], centers,
                                                             texts, rows, labeled):
            along += [start, end, None]
            across += [-row, -row, None]
            if show_label:
                label_along.append(center)
                label_across.append(-row - 0.4)
                labels.append(text)
        return along, across, label_along, label_across, labels, max(rows, default=0) + 1

    def _draw_genes(self):
        if self.genes is None:
            return
        line_style = {'width': 6, 'color': '#1f4e79'}
        if self._gene_traces:
            along, across, label_along, label_across, labels, n_rows = self._gene_rows(self.x_range)
            for position, (lines_index, text_index) in self._gene_traces.items():
                self.figure.data[lines_index].update(x=along, y=across, line=line_style)
                self.figure.data[text_index].update(x=label_along, y=label_across, text=labels)
                _, y_axis = self._gene_axes[position]
                self.figure.layout[self._layout_key(y_axis)].range = [-n_rows, 0.6]

        if self._left_gene_traces:
            along, across, label_along, label_across, labels, n_rows = self._gene_rows(self.y_range)
            label_annotations = []
            for position, lines_index in self._left_gene_traces.items():
                self.figure.data[lines_index].update(x=across, y=along, line=line_style)
                x_axis, y_axis = self._left_gene_axes[position]
                self.figure.layout[self._layout_key(x_axis)].range = [-n_rows, 0.6]
                # Rotated 90° so the strand arrow points down the y-axis, as genomic position increases.
                label_annotations += [{'text': label, 'x': x, 'y': y, 'xref': x_axis, 'yref': y_axis,
                                       'textangle': 90, 'showarrow': False, 'font': {'size': 10}}
                                      for label, x, y in zip(labels, label_across, label_along)]
            self._left_label_annotations = label_annotations
            self.figure.layout.annotations = self._title_annotations + self._left_label_annotations

    def _update_status(self):
        x_span = int(self.x_range[1] - self.x_range[0])
        self._region_box.value = f"{self.chrom}:{int(self.x_range[0]):,}-{int(self.x_range[1]):,}"
        self._status.value = f"<b>{x_span:,} bp</b> &nbsp; resolution <b>{self.resolution:,} bp</b>"

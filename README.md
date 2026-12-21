# CoolBox — with grid subplots and interactive contact maps

This is a modified version of [CoolBox](https://github.com/GangCaoLab/CoolBox) by Gang Cao's lab,
a toolkit for plotting Hi-C / Micro-C contact maps alongside genomic tracks. It keeps all of
CoolBox's original functionality and adds:

| Feature | What it gives you |
|---|---|
| [`GridFrame`](#gridframe) | Place several CoolBox frames in one figure, on a grid: two conditions side by side, several regions as panels, or any mix. |
| [`sync_value_range`](#sync_value_range) | Put several tracks on one shared y-axis or color scale so they can be compared directly. |
| [`InteractiveContactGrid`](#interactivecontactgrid-and-contactpanel) | Zoomable, linked contact maps in Jupyter that re-read the `.mcool` at a suitable resolution on every zoom. |
| [`DataFrameBedGraph`](#dataframebedgraph) | A bedGraph-style track drawn straight from a pandas DataFrame column, with no file needed. |
| [Legends on signal tracks](#legends-on-signal-tracks-label-show_legend) | `label=` and `show_legend=` for BigWig, BedGraph and the other histogram-style tracks. |

It also includes [several bug fixes](#bug-fixes-in-this-version), and upstream CoolBox changes up
to December 2026.

## Installation

```bash
pip install git+https://github.com/ao4010/CoolBox.git
```

This installs under the package name `coolbox`, so it replaces the official CoolBox release in
that environment. To work on the code itself, clone the repository and install it in editable mode:

```bash
git clone https://github.com/ao4010/CoolBox.git
cd CoolBox
pip install -e .
```

Everything below is imported with:

```python
from coolbox.api import *
```

## Quick start: two conditions side by side

Build one frame per condition, point each at the region, share the color scale, and place them
on a 1 × 2 grid:

```python
from coolbox.api import *

region = "chr9:4,000,000-6,000,000"

cool_a = Cool("conditionA.mcool", style="matrix", title="Condition A")
cool_b = Cool("conditionB.mcool", style="matrix", title="Condition B")
signal_a = BigWig("conditionA_H3K27ac.bw", title="H3K27ac A")
signal_b = BigWig("conditionB_H3K27ac.bw", title="H3K27ac B")

# Same color scale on both contact maps, same y-axis on both signal tracks.
sync_value_range([cool_a, cool_b], region, region, percentile=(1, 99))
sync_value_range([signal_a, signal_b], region)

frame_a = Frame(width=18) + XAxis() + cool_a + signal_a + GTF("genes.gtf", title="Genes")
frame_b = Frame(width=18) + XAxis() + cool_b + signal_b + GTF("genes.gtf", title="Genes")
frame_a.goto(region)
frame_b.goto(region)

grid = GridFrame(1, 2)
grid[0, 0] = frame_a
grid[0, 1] = frame_b
fig = grid.plot()
fig            # display in Jupyter
fig.savefig("conditions.pdf", bbox_inches="tight")
```

Keep a variable for each track you want to sync. `sync_value_range` changes the track objects
themselves, so the frames built from them pick up the shared range.

## Several regions as subplots

Each frame remembers the one region it was last pointed at, so build a separate frame per region.
A small function makes that easy:

```python
regions = ["chr9:4,000,000-4,600,000", "chr9:4,800,000-5,400,000",
           "chr9:5,400,000-6,000,000", "chr9:4,200,000-4,500,000"]

def region_frame():
    return Frame(width=14) + XAxis() + Cool("conditionA.mcool", style="matrix") + GTF("genes.gtf")

grid = GridFrame(2, 2, wspace=1.5, hspace=1.5)
for index, region in enumerate(regions):
    frame = region_frame()
    frame.goto(region)
    grid[index // 2, index % 2] = frame
grid.plot()
```

A frame can also span several cells, using slices as with NumPy:

```python
grid = GridFrame(2, 2)
grid[0, :] = overview_frame   # whole top row
grid[1, 0] = zoom_left_frame
grid[1, 1] = zoom_right_frame
```

## API reference

### `GridFrame`

```python
GridFrame(nrows, ncols, wspace=1.0, hspace=1.0)
```

Arranges several independently built `Frame` objects in one matplotlib figure.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `nrows`, `ncols` | `int` | required | Shape of the grid. Both must be positive. |
| `wspace` | `float` | `1.0` | Horizontal gap between cells, in cm. |
| `hspace` | `float` | `1.0` | Vertical gap between cells, in cm. |

**Placing frames:** `grid[row, col] = frame`. Rows and columns can be integers (negative counts
from the end) or slices (`grid[1, :]`, `grid[0:2, 0]`) to span several cells. A position outside
the grid raises `IndexError`.

**`grid.plot(close_fig=True)`** draws all placed frames and returns the
`matplotlib.figure.Figure`. With `close_fig=True` (the default) the figure is closed after drawing,
so it is not shown twice in Jupyter: display it by leaving `fig` as the last line of a cell, or save
it with `fig.savefig(...)`.

How sizing works:

- Every frame is drawn at its **own natural size**: its `width`, and the sum of its tracks'
  heights. A track looks the same in a grid as it does plotted on its own.
- Each grid row is as tall as its tallest frame and each column as wide as its widest frame. A
  smaller frame sits in the top-left corner of its cell with blank space around it. It is never
  stretched.
- The overall figure size follows from the frames, so set sizes on the frames
  (`Frame(width=...)`, track `height=`) rather than on the figure.

Requirements and errors:

- **Call `frame.goto(region)` on every frame before `grid.plot()`.** `GridFrame` only arranges
  frames and has no region of its own. A frame without a region raises `ValueError`.
- `grid.plot()` on an empty grid raises `ValueError`.

### `Frame.natural_size()`

```python
width, height = frame.natural_size()
```

Returns the `(width, height)` in cm that `frame` will occupy when plotted, given its tracks and
current region. Call it after `frame.goto(...)`, because some tracks (e.g. TADs) size themselves from
the region. `GridFrame` uses this to lay out the grid. `Frame.plot()` works exactly as before.

### `sync_value_range`

```python
sync_value_range(tracks, gr, gr2=None, min_value=None, max_value=None, percentile=None)
```

Gives several tracks the same `min_value` / `max_value`, so they can be compared directly. For
BigWig / BedGraph tracks this is the y-axis range; for Cool / DotHiC contact maps it is the color
scale. Call it **before plotting**. It returns the `(min_value, max_value)` it applied.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `tracks` | list of tracks | required | The tracks to put on one scale. |
| `gr` | `str` or `GenomeRange` | required | Region whose data is used to compute the range, e.g. `"chr9:4000000-6000000"`. Not used if both `min_value` and `max_value` are given. |
| `gr2` | `str` or `GenomeRange` | `None` | Second region, for 2D tracks (contact maps). |
| `min_value`, `max_value` | `float` | `None` | Set the limit explicitly. Any limit left as `None` is computed from the tracks' data. |
| `percentile` | `(low, high)` | `None` | Compute missing limits as these percentiles of all tracks' data pooled together, e.g. `(1, 99)`, instead of the absolute min / max. Recommended for contact maps, where a few very strong bins near the diagonal can otherwise wash out the rest of the map. |

Notes:

- Values are compared in the same space the tracks plot in. Contact maps use CoolBox's default
  log transform, so the returned range is in log units for them.
- For contact maps, empty bins (which CoolBox fills with a tiny placeholder value) are left out
  when computing the minimum, the same way a single map's automatic color scale does. Otherwise the
  minimum is pulled down so far that the map looks uniformly saturated.
- Raises `ValueError` if none of the tracks have data in the region.

### `DataFrameBedGraph`

```python
DataFrameBedGraph(df, value_col, **kwargs)
```

A BedGraph track that reads from a pandas DataFrame instead of a file. This is handy when one table
holds several score columns, e.g. insulation scores at several window sizes: pick the column to show,
with no need to write one file per column.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `df` | `pandas.DataFrame` | required | Must have `chrom`, `start` and `end` columns, plus `value_col`. A missing column raises `ValueError`. |
| `value_col` | `str` | required | Column to plot. |
| `**kwargs` | | | Any BedGraph property: `title`, `height`, `color`, `style`, `min_value`, `max_value`, and so on. `label` defaults to `value_col`. |

```python
import pandas as pd

insulation = pd.read_csv("insulation.tsv", sep="\t")   # chrom, start, end, 4kb, 10kb, ...
track = DataFrameBedGraph(insulation, "10kb", title="Insulation (10 kb)", style="line")
```

To overlay a second column on the same axes, turn the class into a coverage with CoolBox's
`track_to_coverage` and add it to the track:

```python
DataFrameBedGraphCoverage = track_to_coverage(DataFrameBedGraph)

insulation_track = (
    DataFrameBedGraph(insulation, "4kb", style="line", show_legend=True)
    + DataFrameBedGraphCoverage(insulation, "10kb", style="line", color="blue")
)
```

### Legends on signal tracks (`label`, `show_legend`)

BigWig, BedGraph, DataFrameBedGraph and the other histogram-style tracks accept two new properties:

| Property | Type | Default | Description |
|---|---|---|---|
| `label` | `str` | `None` | Legend entry for this track's curve. Used with `style="line"` or `style="fill"`. |
| `show_legend` | `bool` | `False` | Draw a legend on this track's axes, after any overlaid coverages are drawn, so their labels appear too. |

```python
signal = (
    BigWig("conditionA.bw", style="line", label="Condition A", show_legend=True)
    + BigWigCoverage("conditionB.bw", style="line", label="Condition B", color="red")
)
```

### `InteractiveContactGrid` and `ContactPanel`

A grid of linked contact maps you can zoom and pan in a Jupyter notebook. Every zoom re-reads
only the visible window from each `.mcool`, at the finest resolution that keeps the view under
`max_bins` bins per axis, so a 2 Mb overview and a 5 kb close-up are both drawn at a sensible
resolution. It uses plotly widgets and needs a notebook with ipywidgets support, such as
JupyterLab or Jupyter Notebook.

```python
from coolbox.api import ContactPanel, InteractiveContactGrid

panels = {
    (0, 0): ContactPanel("Condition A", "conditionA.mcool", balance=True),
    (0, 1): ContactPanel("Condition B", "conditionB.mcool", balance=True),
    (1, 0): ContactPanel("A vs B", "conditionA.mcool", lower_path="conditionB.mcool",
                         balance=True, upper_label="A", lower_label="B"),
}
grid = InteractiveContactGrid(panels, "chr9:4,000,000-6,000,000", genes="genes.bed")
grid.show()
```

Above the maps is a row of controls: a **Region** box (type a region or a gene name), **Go**,
**Reset** (back to the starting region) and **Diagonal** (snap the vertical range to the horizontal
one). Zooming or panning one map moves all of them.

#### `ContactPanel`

One map in the grid.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `label` | `str` | required | Panel title. |
| `path` | `str` | required | `.mcool` (multi-resolution) or `.cool` (single resolution) file. |
| `balance` | `bool` | `False` | Use the cooler's balancing weights. |
| `per_billion` | `bool` | `False` | Scale to contacts per billion total contacts, so raw maps with different sequencing depths can share a color scale. |
| `show_genes` | `bool` | `True` | Draw the gene track under this panel (if the grid has `genes`). |
| `show_genes_left` | `bool` | `False` | Also draw a vertical gene track to the left of this panel, following its y-axis. |
| `lower_path` | `str` | `None` | Make this a split map: `path` fills the upper triangle and diagonal, `lower_path` the lower triangle. Both are read at the same resolution, with the same `balance` and `per_billion` settings. The two files must share at least one resolution. |
| `upper_label`, `lower_label` | `str` | `"upper"`, `"lower"` | Names of the two halves of a split map, shown under the title. |

#### `InteractiveContactGrid`

```python
InteractiveContactGrid(panels, region, genes=None, markers=None, max_bins=500,
                       min_resolution=0, gene_flank=50_000, log=True, exclude_diagonal=None,
                       color_percentile=99.5, vmin=None, vmax=None, shared_color=True,
                       rescale_on_zoom=True, colorscale="Reds", panel_size=450,
                       gene_track_height=80, lock_aspect=True, padding=0.25,
                       refresh_delay=0.15)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `panels` | `dict` | required | `{(row, column): ContactPanel}`. Must contain at least one panel. |
| `region` | `str` | required | Starting region (`"chr9:4,000,000-6,000,000"`) or a gene name (needs `genes`). |
| `genes` | `str` or `DataFrame` | `None` | Gene annotation: a BED file (columns chrom, start, end, name, score, strand) or a DataFrame with `chrom`, `start`, `end` and `name` (or `gene`) columns. Used for the gene tracks and to look up gene names typed in the Region box. |
| `markers` | list of `int` | `None` | Genomic positions drawn as vertical dashed lines. When `region` is a gene name, defaults to the gene's start and end. |
| `max_bins` | `int` | `500` | Maximum bins per axis. Sets which resolution is chosen at each zoom level. Larger values are sharper but slower. |
| `min_resolution` | `int` | `0` | Finest resolution in bp ever fetched. Zooming in further keeps this resolution. |
| `gene_flank` | `int` | `50000` | Flank in bp added on each side of a gene when jumping to it by name. |
| `log` | `bool` | `True` | Show log10 values. |
| `exclude_diagonal` | `int` | `None` | Hide contacts within this many bp of the diagonal. `None` hides nothing. |
| `color_percentile` | `float` | `99.5` | Percentile used for the upper color limit when `vmax` is not set. |
| `vmin`, `vmax` | `float` | `None` | Fixed color limits, in log10 units when `log=True`. |
| `shared_color` | `bool` | `True` | One color scale for all panels. `False` scales each panel separately. |
| `rescale_on_zoom` | `bool` | `True` | Recompute automatic color limits after each zoom. Bin values change with resolution, so fixed automatic limits drift out of range when zooming far. |
| `colorscale` | `str` or `list` | `"Reds"` | Any [plotly colorscale](https://plotly.com/python/builtin-colorscales/). |
| `panel_size` | `int` | `450` | Width and height of each map, in pixels. |
| `gene_track_height` | `int` | `80` | Thickness of each gene track, in pixels. |
| `lock_aspect` | `bool` | `True` | Keep the horizontal and vertical spans equal. A zoom on one axis only (e.g. scrolling over a gene track) is applied to the other axis too. |
| `padding` | `float` | `0.25` | Fraction of the view fetched beyond each edge, so short pans need no re-read. |
| `refresh_delay` | `float` | `0.15` | Seconds to wait after the last zoom or pan before re-reading data, so a continuous scroll triggers one read instead of many. |

Methods:

| Method | Description |
|---|---|
| `show()` | Display the controls and the maps in the notebook. |
| `goto(target)` | Jump to a region or gene name and redraw. A gene is shown with `gene_flank` on each side, and its boundaries become the markers. |
| `reset()` | Return to the starting region. |
| `find_gene(name)` | Return `(chrom, start, end)` covering all annotation rows for gene `name`. Tries an exact match first, then a case-insensitive one. |
| `set_markers(positions)` | Replace the dashed marker lines. |
| `set_color_range(vmin, vmax)` | Fix the color limits. Pass `None` to go back to automatic limits. |
| `set_panel_size(panel_size, gene_track_height=None)` | Resize every map (and optionally the gene tracks). |
| `refresh(force=False)` | Re-read any panel whose data no longer covers the view. `force=True` re-reads all of them. |

## Tips and limitations

- **Frame titles are not drawn inside a `GridFrame`.** Use track titles (`title=` on each track) to
  label panels.
- The default frame width is 40 cm, so a grid of several default frames is very wide. Set a width
  on each frame, e.g. `Frame(width=15) + ...`.
- Build a new frame for each grid cell. A frame stores only one region, so the same frame object
  cannot show two regions in one grid.
- `sync_value_range` changes the tracks' `min_value` and `max_value` in place. Call it again if you
  change regions.

## Bug fixes in this version

- `track + coverage` no longer changes the original `track`, so one base track can be reused in
  several combinations without overlays leaking between them.
- Adding a feature to a frame (e.g. `frame + Color("red")`) now also applies it to the last track's
  overlaid coverages.
- `Frame.goto(gr, gr2)` now stores `gr2` correctly as the second region (it previously stored `gr`).
- Matrix-style Hi-C peak boxes are anchored at the loop's start corner.
- Readers work with newer oxbow versions (0.7 and later), including GTF attributes with repeated
  keys such as `tag`.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests
```

## License and credit

CoolBox is developed by [Gang Cao's lab](https://github.com/GangCaoLab/CoolBox) and released
under the GNU General Public License v3, which this modified version keeps (see [LICENSE](LICENSE)).
If you use it in published work, please cite the original CoolBox paper (below).

---

*The original CoolBox README follows.*

Flexible, user-friendly genomic data visualization toolkit. 

![](docs/images/api_and_cli.png)

## Highlights:

* Multi-omics data interactively visualization.
* User-friendly [API (ggplot2-like Python EDSL)](https://gangcaolab.github.io/CoolBox/quick_start_API.html) and [CLI](https://gangcaolab.github.io/CoolBox/quick_start_CLI.html).
* Show within Jupyter notebook.
* Ease to fetch data and in cooperation with other Python package.
* Ease to implement/add custom track and integrate into CoolBox.

More details please read the [documentation](https://gangcaolab.github.io/CoolBox/index.html).
Interactively online demo: [binder](https://mybinder.org/v2/gh/GangCaoLab/CoolBox/master?filepath=tests%2FTestRegion.ipynb)

## Develop

See [CONTRIBUTING.md](https://github.com/GangCaoLab/CoolBox/blob/master/CONTRIBUTING.md) 

## Citation

```
@article{xu2021coolbox,
  title={CoolBox: A flexible toolkit for visual analysis of genomics data},
  author={Xu, Weize and Zhong, Quan and Lin, Da and Zuo, Ya and Dai, Jinxia and Li, Guoliang and Cao, Gang},
  journal={BMC bioinformatics},
  volume={22},
  number={1},
  pages={1--9},
  year={2021},
  publisher={Springer}
}
```

## Thanks

+ [pyGenomeTracks](https://github.com/deeptools/pyGenomeTracks),
CoolBox's plot system is fork from it.

### Contributors 
This project exists thanks to all the people who contribute. 

<a href="https://github.com/GangCaoLab/CoolBox/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=GangCaoLab/CoolBox" />
</a>


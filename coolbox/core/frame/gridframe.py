from copy import copy

import matplotlib.pyplot as plt

from coolbox.utilities import cm2inch, get_logger

log = get_logger(__name__)


class GridFrame:
    """
    Compose multiple, independently-built `Frame` objects into a single
    figure, arranged on a matplotlib `GridSpec`.

    Each `Frame` is plotted at exactly its own natural size (see
    `Frame.natural_size`); any leftover space in a row/column shared with a
    differently-sized frame becomes blank padding rather than distortion of
    that frame's own tracks.

    Each `Frame` must already be pointed at the genomic range it should show
    (via `frame.goto(gr)`) before being placed in the grid - `GridFrame` is
    purely a spatial composer and has no notion of genomic range itself.

    Parameters
    ----------
    nrows, ncols : int
        Shape of the outer grid.

    wspace, hspace : float
        Horizontal/vertical gap between grid cells, in cm. Default 1.

    Examples
    --------
    >>> from coolbox.api import *
    >>> frame1 = XAxis() + BigWig("tests/test_data/bigwig_chr9_4000000_6000000.bw")
    >>> frame1.goto("chr9:4000000-6000000")
    >>> frame2 = XAxis() + BigWig("tests/test_data/bigwig_chr9_4000000_6000000.bw")
    >>> frame2.goto("chr9:4000000-6000000")
    >>> grid = GridFrame(1, 2)
    >>> grid[0, 0] = frame1
    >>> grid[0, 1] = frame2
    >>> fig = grid.plot()
    """

    def __init__(self, nrows: int, ncols: int, wspace: float = 1.0, hspace: float = 1.0):
        assert nrows > 0 and ncols > 0, "nrows and ncols must be positive"
        self.nrows = nrows
        self.ncols = ncols
        self.wspace = wspace
        self.hspace = hspace
        self._placements = []  # list of (row_slice, col_slice, frame)

    @staticmethod
    def _to_slice(key, n):
        if isinstance(key, slice):
            return key
        if key < 0:
            key += n
        return slice(key, key + 1)

    def __setitem__(self, key, frame):
        """
        Place a `Frame` at a cell or span of the grid.

        >>> grid = GridFrame(2, 2)
        >>> grid[0, 0] = frame_a  # doctest: +SKIP
        >>> grid[1, :] = frame_b  # spans both columns of row 1  # doctest: +SKIP
        """
        row_key, col_key = key
        row_slice = self._to_slice(row_key, self.nrows)
        col_slice = self._to_slice(col_key, self.ncols)
        row_start, row_stop, _ = row_slice.indices(self.nrows)
        col_start, col_stop, _ = col_slice.indices(self.ncols)
        if row_start < 0 or row_stop > self.nrows or row_start >= row_stop:
            raise IndexError(f"Row placement {row_key} is out of bounds for {self.nrows} rows")
        if col_start < 0 or col_stop > self.ncols or col_start >= col_stop:
            raise IndexError(f"Column placement {col_key} is out of bounds for {self.ncols} columns")
        self._placements.append((row_slice, col_slice, frame))

    def plot(self, close_fig: bool = True):
        """
        Plot all placed frames into one shared figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
        """
        if not self._placements:
            raise ValueError("No frames have been placed in this GridFrame yet.")

        sizes = []
        for row_slice, col_slice, frame in self._placements:
            if frame.current_range is None:
                raise ValueError(
                    f"Frame at grid position (rows={row_slice}, cols={col_slice}) has no "
                    "current_range set. Call frame.goto(gr) before adding it to a GridFrame."
                )
            width, height = frame.natural_size()
            sizes.append((row_slice, col_slice, frame, width, height))

        # Row/column sizes are derived from each frame's own natural size, so
        # a track's declared height/width renders at the same physical size
        # whether it's alone or in a grid. A span's natural size is spread
        # evenly across the rows/columns it touches.
        row_h = [0.0] * self.nrows
        col_w = [0.0] * self.ncols
        for row_slice, col_slice, frame, width, height in sizes:
            rows = list(range(*row_slice.indices(self.nrows)))
            cols = list(range(*col_slice.indices(self.ncols)))
            h_per_row = height / len(rows)
            w_per_col = width / len(cols)
            for r in rows:
                row_h[r] = max(row_h[r], h_per_row)
            for c in cols:
                col_w[c] = max(col_w[c], w_per_col)

        total_width = sum(col_w) + (self.ncols - 1) * self.wspace
        total_height = sum(row_h) + (self.nrows - 1) * self.hspace
        mean_col_w = sum(col_w) / self.ncols
        mean_row_h = sum(row_h) / self.nrows
        # Convert the desired absolute cm gap into GridSpec's fractional
        # wspace/hspace (defined relative to the mean cell width/height).
        wspace_frac = (self.wspace / mean_col_w) if (self.ncols > 1 and mean_col_w > 0) else 0
        hspace_frac = (self.hspace / mean_row_h) if (self.nrows > 1 and mean_row_h > 0) else 0

        fig = plt.figure(figsize=cm2inch(total_width, total_height))
        outer = fig.add_gridspec(
            self.nrows, self.ncols,
            height_ratios=row_h, width_ratios=col_w,
            wspace=wspace_frac, hspace=hspace_frac,
            left=0, right=1, bottom=0, top=1)

        for row_slice, col_slice, frame, width, height in sizes:
            cell = outer[row_slice, col_slice]
            rows = list(range(*row_slice.indices(self.nrows)))
            cols = list(range(*col_slice.indices(self.ncols)))
            cell_w = sum(col_w[c] for c in cols)
            cell_h = sum(row_h[r] for r in rows)

            if abs(cell_w - width) < 1e-6 and abs(cell_h - height) < 1e-6:
                # Exact fit already - skip the padding split entirely.
                frame_spec = cell
            else:
                # Pad, don't stretch: reserve exactly this frame's natural
                # size (top-left), leaving the rest of the cell blank.
                pad = cell.subgridspec(
                    2, 2,
                    width_ratios=[width, max(cell_w - width, 1e-6)],
                    height_ratios=[height, max(cell_h - height, 1e-6)],
                    wspace=0, hspace=0)
                frame_spec = pad[0, 0]

            gr = frame.current_range
            gr2 = getattr(frame, 'current_range2', None)
            frame._plot_into(fig, frame_spec, copy(gr), gr2=copy(gr2) if gr2 is not None else None)

        if close_fig:
            plt.close(fig)
        return fig

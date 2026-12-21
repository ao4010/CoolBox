from coolbox.utilities import GenomeRange
from .base import HistBase
from .bedgraph import BedGraph


class DataFrameBedGraph(BedGraph):
    """
    BedGraph-style track backed by an in-memory pandas DataFrame column,
    instead of a bedGraph file on disk.

    Useful for signal that naturally comes as one DataFrame with several
    candidate score columns (e.g. insulation scores computed at several
    window sizes) - just pick the column to display, no need to split it
    into separate per-column files first.

    Parameters
    ----------
    df : pandas.DataFrame
        Must have `chrom`, `start`, `end` columns, plus `value_col`.

    value_col : str
        Name of the column in `df` to use as this track's value.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({
    ...     "chrom": ["chr1", "chr1"], "start": [0, 2000], "end": [2000, 4000],
    ...     "4kb": [0.1, 0.2], "10kb": [0.3, 0.4],
    ... })
    >>> track = DataFrameBedGraph(df, "10kb", title="Insulation (10kb)")
    """

    def __init__(self, df, value_col, **kwargs):
        kwargs.setdefault('label', value_col)
        properties = BedGraph.DEFAULT_PROPERTIES.copy()
        properties.update(kwargs)
        # Skip BedGraph.__init__ (it requires a file path and builds a
        # file-based reader) and go straight to HistBase.__init__ instead.
        # Do this before validating df below, so that if validation raises,
        # self.properties still exists - Track.__del__ depends on it and
        # otherwise fails when this half-constructed object is later
        # garbage-collected.
        HistBase.__init__(self, **properties)

        required = {'chrom', 'start', 'end', value_col}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"df is missing required column(s): {sorted(missing)}")
        self.df = df
        self.value_col = value_col

    def fetch_data(self, gr: GenomeRange, **kwargs):
        sub = self.df[
            (self.df['chrom'] == gr.chrom) &
            (self.df['end'] > gr.start) &
            (self.df['start'] < gr.end)
        ]
        out = sub[['chrom', 'start', 'end', self.value_col]].rename(columns={self.value_col: 'value'})
        return out.reset_index(drop=True)

import numpy as np
import pandas as pd

from .genome import GenomeRange

__all__ = ["sync_value_range"]


def sync_value_range(tracks, gr: GenomeRange, gr2: GenomeRange = None, min_value=None, max_value=None):
    """
    Set a matching value range on all given tracks, so they can be compared
    directly against each other.

    This is the same `min_value`/`max_value` property either way, so this
    one helper covers both:
    - BigWig/BedGraph tracks, where it controls the y-axis range.
    - Cool/DotHiC tracks, where it controls the color-scale range
      (see `HicMatBase.matrix_val_range`).

    Parameters
    ----------
    tracks : list of Track
        The tracks to synchronize.

    gr : {str, GenomeRange}
        Genomic range to fetch each track's data over, when auto-computing
        the shared range (ignored if both `min_value` and `max_value` are
        given explicitly).

    gr2 : {str, GenomeRange}, optional
        Second genomic range, for 2D tracks (e.g. Cool/DotHiC).

    min_value, max_value : float, optional
        Explicit shared range. If either is omitted, it's computed as the
        min/max across all `tracks`' data for `gr`/`gr2`. For matrix-style
        (e.g. Cool/DotHiC) tracks, this excludes bins at each track's
        absolute floor when computing min_value, matching
        `HicMatBase.matrix_val_range`'s own 'auto' behavior - see the Notes
        below.

    Notes
    -----
    For matrix-style tracks, bins with no observed contacts are filled with
    a tiny sentinel value before any log transform (`fill_zero_nan`), which
    can make up the majority of bins in a sparse region. Including that
    sentinel in an auto-computed min_value drags it so far down that the
    real dynamic range collapses into a thin band near max_value - visually,
    every track looks uniformly saturated and fine structure disappears.
    This is excluded the same way `matrix_val_range`'s own 'auto' mode
    already does per-track.

    Returns
    -------
    (min_value, max_value) : tuple of float
        The range that was applied.
    """
    if not isinstance(gr, GenomeRange):
        gr = GenomeRange(gr)
    if gr2 is not None and not isinstance(gr2, GenomeRange):
        gr2 = GenomeRange(gr2)

    if min_value is None or max_value is None:
        mins, maxs = [], []
        for track in tracks:
            # fetch_plot_data (not fetch_data) so min_value/max_value end up
            # in the same space actually compared against at plot time -
            # e.g. Cool/DotHiC's default log transform is applied here, not
            # in fetch_data's raw matrix.
            data = track.fetch_plot_data(gr, gr2=gr2)
            if isinstance(data, pd.DataFrame):
                if data.shape[0] == 0:
                    continue
                mins.append(data['value'].min())
                maxs.append(data['value'].max())
            else:
                arr = np.asarray(data)
                finite = arr[np.isfinite(arr)]
                if finite.size == 0:
                    continue
                # Match HicMatBase.matrix_val_range's own 'auto' behavior:
                # exclude bins at the absolute floor. For Cool/DotHiC these
                # are ProcessHicMat.fill_zero_nan's SMALL_VALUE sentinel
                # (log-transformed to a large negative outlier) used to
                # fill zero/NaN bins - not real signal. Including it drags
                # min_value down so far that the real dynamic range
                # collapses into a thin band near max_value.
                floor = finite.min()
                above_floor = finite[finite > floor]
                mins.append(above_floor.min() if above_floor.size > 0 else floor)
                maxs.append(finite.max())
        if not mins:
            raise ValueError("None of the given tracks returned data for the given range.")
        if min_value is None:
            min_value = min(mins)
        if max_value is None:
            max_value = max(maxs)

    for track in tracks:
        track.properties['min_value'] = min_value
        track.properties['max_value'] = max_value

    return min_value, max_value

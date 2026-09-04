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
        min/max across all `tracks`' data for `gr`/`gr2`.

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
                mins.append(finite.min())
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

import numpy as np
import pandas as pd

from .genome import GenomeRange

__all__ = ["sync_value_range"]


def sync_value_range(tracks, gr: GenomeRange, gr2: GenomeRange = None, min_value=None, max_value=None,
                     percentile=None):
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
        Explicit shared range. If either is omitted, it's computed from all
        `tracks`' data for `gr`/`gr2` - as the literal min/max by default,
        or as `percentile` of the pooled data if given. For matrix-style
        (e.g. Cool/DotHiC) tracks, this excludes bins at each track's
        absolute floor first either way, matching `HicMatBase.matrix_val_range`'s
        own 'auto' behavior - see the Notes below.

    percentile : (float, float), optional
        If given, and either `min_value` or `max_value` is not given
        explicitly, compute the missing one as this percentile (e.g.
        `(2, 98)`) of all `tracks`' pooled data instead of the literal
        min/max. Robust to a handful of extreme values (e.g. the strong
        near-diagonal signal in a Hi-C matrix, or a few outlier
        observed/expected ratios) dominating the range - see the Notes
        below for why that matters when syncing two tracks with different
        natural dynamic ranges. Ignored if both `min_value` and `max_value`
        are given explicitly.

    Notes
    -----
    For matrix-style tracks, bins with no observed contacts are filled with
    a tiny sentinel value before any log transform (`fill_zero_nan`), which
    can make up the majority of bins in a sparse region. Including that
    sentinel in an auto-computed min_value drags it so far down that the
    real dynamic range collapses into a thin band near max_value - visually,
    every track looks uniformly saturated and fine structure disappears.
    This is excluded the same way `matrix_val_range`'s own 'auto' mode
    already does per-track, whether or not `percentile` is given.

    Separately: syncing the literal min/max of two tracks with different
    natural ranges can shift one track's own values toward the saturated
    end of the scale even though neither its own min nor max changed by
    much in isolation - e.g. if one track's own minimum is higher than the
    other's, syncing pulls its floor down to match, which pushes all of
    its real values higher in the shared color range. `percentile` doesn't
    eliminate this trade-off (some information is genuinely lost whenever
    two different distributions share one scale), but pooling across both
    tracks before picking a percentile is far less sensitive to a handful
    of outlier bins driving that shift than the literal min/max is.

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
        mins, maxs, pooled = [], [], []
        for track in tracks:
            # fetch_plot_data (not fetch_data) so min_value/max_value end up
            # in the same space actually compared against at plot time -
            # e.g. Cool/DotHiC's default log transform is applied here, not
            # in fetch_data's raw matrix.
            data = track.fetch_plot_data(gr, gr2=gr2)
            if isinstance(data, pd.DataFrame):
                if data.shape[0] == 0:
                    continue
                values = data['value'].to_numpy()
                values = values[np.isfinite(values)]
                if values.size == 0:
                    continue
                mins.append(values.min())
                maxs.append(values.max())
                if percentile is not None:
                    pooled.append(values)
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
                if percentile is not None:
                    pooled.append(above_floor if above_floor.size > 0 else finite)
        if not mins:
            raise ValueError("None of the given tracks returned data for the given range.")

        if percentile is not None:
            pooled_values = np.concatenate(pooled)
            lo_pct, hi_pct = percentile
            if min_value is None:
                min_value = float(np.percentile(pooled_values, lo_pct))
            if max_value is None:
                max_value = float(np.percentile(pooled_values, hi_pct))
        else:
            if min_value is None:
                min_value = min(mins)
            if max_value is None:
                max_value = max(maxs)

    for track in tracks:
        track.properties['min_value'] = min_value
        track.properties['max_value'] = max_value

    return min_value, max_value

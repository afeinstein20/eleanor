"""Systematics correction for eleanor light curves.

Implements the approach of Vanderburg et al. (2019, ApJ 881, L19):

1. Long-timescale behaviour is modelled with a cubic basis spline (knots
   roughly every 1.5 days) fit with iterative outlier rejection. The spline
   has discontinuities wherever there is a gap in the data.
2. Short-timescale systematics are removed by decorrelating the flattened
   light curve against regressors built from the TESS spacecraft quaternions,
   using linear least squares with iterative 3-sigma clipping until the set
   of rejected points stops changing.

The quaternion regressor options follow Vanderburg et al. (2019) and the QLP
release notes of Kunimoto et al. (2022, arXiv:2211.04387).

The result is a FLATTENED light curve intended for transit and eclipse
searches. The spline and the regression remove or distort essentially all
astrophysical variability (rotation, pulsations, RR Lyrae, ...), so the output
must not be used to study variable stars.

Nothing in this module touches the network or the file system.
"""
import warnings

import numpy as np
from scipy.interpolate import BSpline

__all__ = ['segment_edges', 'bspline_basis', 'choose_knot_spacing', 'iterative_lstsq',
           'quaternion_regressors', 'prepare_regressors', 'correct_systematics']


def segment_edges(time, gap=0.5):
    """Return (start, stop) index pairs of contiguous segments.

    A new segment starts wherever consecutive timestamps are separated by
    more than ``gap`` days.
    """
    time = np.asarray(time)
    breaks = np.where(np.diff(time) > gap)[0] + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [len(time)]))
    return list(zip(starts, stops))


def bspline_basis(time, knot_spacing=1.5, gap=0.5, order=3, mask=None):
    """Design matrix of a basis spline with discontinuities at data gaps.

    Segments and knots are defined by the cadences in ``mask`` (default: all
    finite times). Each segment (see `segment_edges`) gets its own
    independent cubic spline with evenly spaced interior knots roughly
    ``knot_spacing`` days apart, so the model is free to jump across gaps.
    Segments too short to support a spline fall back to a straight line (or a
    constant). Cadences outside a segment's masked range (e.g. flagged data at
    the start of an orbit) belong to the nearest segment and see the spline
    held constant at its end value, instead of an unconstrained extrapolation.

    Returns an array of shape (len(time), n_basis).
    """
    time = np.asarray(time, dtype=float)
    if mask is None:
        mask = np.isfinite(time)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(time)
    good_t = time[mask]
    edges = [(good_t[a], good_t[b - 1]) for a, b in segment_edges(good_t, gap)]

    # assign every cadence to a segment: split halfway between segments
    mids = [(edges[i][1] + edges[i + 1][0]) / 2 for i in range(len(edges) - 1)]
    seg_of = np.searchsorted(mids, np.nan_to_num(time, nan=good_t[0]))

    designs = []
    for k, (t0, t1) in enumerate(edges):
        rows = np.where(seg_of == k)[0]
        x = np.clip(time[rows], t0, t1)           # constant beyond the data
        n_good = np.sum(mask[rows])
        span = t1 - t0
        n_interior = max(int(round(span / knot_spacing)) - 1, 0)
        n_basis = n_interior + order + 1
        if n_good < 2 * n_basis or span <= 0:
            # too few points for a spline: constant + slope
            cols = [np.ones_like(x)]
            if n_good > 2 and span > 0:
                cols.append((x - t0) / span)
            designs.append((rows, np.column_stack(cols)))
            continue
        inner = np.linspace(t0, t1, n_interior + 2)
        knots = np.concatenate(([t0] * order, inner, [t1] * order))
        designs.append((rows, BSpline.design_matrix(x, knots, order).toarray()))

    basis = np.zeros((len(time), sum(d.shape[1] for _, d in designs)))
    col = 0
    for rows, design in designs:
        basis[rows, col:col + design.shape[1]] = design
        col += design.shape[1]
    return basis


def choose_knot_spacing(time, y, mask, gap=0.5, nsigma=3.0,
                        candidates=(0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)):
    """Knot spacing (days) minimizing the Bayesian Information Criterion.

    Follows the QLP approach (Kunimoto et al. 2022): each candidate spacing is
    fit with the robust spline and scored with BIC = n ln(RSS/n) + k ln(n),
    using the points kept by that fit. The smallest allowed spacing is the
    smallest candidate (0.3 days by default).
    """
    best, best_bic = None, np.inf
    for spacing in candidates:
        basis = bspline_basis(time, knot_spacing=spacing, gap=gap, mask=mask)
        coeffs, used = iterative_lstsq(basis, y, mask, nsigma=nsigma)
        n = used.sum()
        rss = np.sum((y[used] - basis[used] @ coeffs) ** 2)
        bic = n * np.log(rss / n) + basis.shape[1] * np.log(n)
        if bic < best_bic:
            best, best_bic = spacing, bic
    return best


def iterative_lstsq(design, y, mask, nsigma=3.0, maxiter=50):
    """Linear least squares with iterative sigma clipping.

    Fits ``y ~ design @ coeffs`` using only points in ``mask``, removes points
    whose residual is more than ``nsigma`` standard deviations from zero, and
    refits until the set of rejected points no longer changes.

    Returns (coeffs, used), where ``used`` is the final boolean mask of points
    included in the fit.
    """
    design = np.asarray(design, dtype=float)
    y = np.asarray(y, dtype=float)
    good = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.all(np.isfinite(design), axis=1)
    used = good.copy()
    coeffs = np.zeros(design.shape[1])
    for _ in range(maxiter):
        if used.sum() <= design.shape[1]:
            warnings.warn('Too few points left for the least-squares fit; stopping clipping early.')
            break
        coeffs = np.linalg.lstsq(design[used], y[used], rcond=None)[0]
        resid = y - design @ coeffs
        sigma = np.std(resid[used])
        new_used = good & (np.abs(resid) < nsigma * sigma)
        if np.array_equal(new_used, used):
            break
        used = new_used
    return coeffs, used


def quaternion_regressors(stats, features='vanderburg2019'):
    """Build regressors from per-cadence quaternion statistics.

    Parameters
    ----------
    stats : dict
        Output of `eleanor.quaternions.bin_quaternions`: arrays ``mean``,
        ``std`` and ``skew``, each of shape (n_cadences, 3) for Q1, Q2, Q3.
    features : {'vanderburg2019', 'qlp'}
        ``'vanderburg2019'``: standard deviation of Q1 and Q2 within each
        exposure (the final choice of Vanderburg et al. 2019).
        ``'qlp'``: the 36 series of Kunimoto et al. (2022): mean, standard
        deviation and skew of Q1-Q3 (9), the products of each pair of
        components for each statistic (9), and the squares of those 18.
        (The release note describes the products for means and standard
        deviations explicitly; including the skews is what makes its stated
        total of 36.)

    Returns an array of shape (n_cadences, n_features).
    """
    if features == 'vanderburg2019':
        return stats['std'][:, :2].copy()
    if features == 'qlp':
        base = [stats['mean'], stats['std'], stats['skew']]
        pairs = [(0, 1), (0, 2), (1, 2)]
        products = [stats[key][:, i] * stats[key][:, j]
                    for key in ('mean', 'std', 'skew') for i, j in pairs]
        base_cols = np.column_stack(base + [np.column_stack(products)])
        return np.column_stack((base_cols, base_cols ** 2))
    raise ValueError("features must be 'vanderburg2019' or 'qlp', not {!r}".format(features))


def prepare_regressors(time, regressors, mask, knot_spacing=1.5, gap=0.5, nsigma=3.0):
    """Detrend and standardize short-timescale regressors.

    Each regressor's long-timescale trend is removed with the same kind of
    robust basis spline used for the light curve (Vanderburg et al. 2019:
    "with long-term trends removed as done for the light curves"), then it is
    scaled to zero mean and unit variance over ``mask``, and finally clipped
    to the range it spans within ``mask`` so the model is never extrapolated
    to extreme values at flagged cadences. Cadences where any regressor is
    undefined (e.g. no quaternion samples) are set to zero, so no correction
    is applied there.

    ``knot_spacing='bic'`` is treated as 1.5 days here: the regressors are
    shared by every light curve of a target, so they use one fixed spacing.
    """
    time = np.asarray(time, dtype=float)
    X = np.array(regressors, dtype=float, ndmin=2)
    if X.shape[0] != len(time):
        X = X.T
    mask = np.asarray(mask, dtype=bool) & np.isfinite(time)
    finite = np.all(np.isfinite(X), axis=1)
    if not isinstance(knot_spacing, (int, float)):
        knot_spacing = 1.5
    basis = bspline_basis(time, knot_spacing=knot_spacing, gap=gap, mask=mask & finite)
    for j in range(X.shape[1]):
        col = np.where(finite, X[:, j], 0.0)
        c, _ = iterative_lstsq(basis, col, mask & finite, nsigma=nsigma)
        col = col - basis @ c
        sd = np.std(col[mask & finite])
        X[:, j] = col / sd if sd > 0 else 0.0
        # Flagged cadences (e.g. momentum dumps) can have regressor values
        # millions of sigma away; never extrapolate the model beyond the
        # range the fit actually saw.
        fit_vals = X[mask & finite, j]
        if fit_vals.size:
            X[:, j] = np.clip(X[:, j], fit_vals.min(), fit_vals.max())
    X[~finite] = 0.0
    return X


def correct_systematics(time, flux, mask, regressors=None, knot_spacing=None,
                        gap=0.5, nsigma=3.0, orbit_break=None, restore_trend=False,
                        prepared=False):
    """Remove long- and short-timescale systematics from a light curve.

    Parameters
    ----------
    time, flux : array-like
        Light curve. ``flux`` may be in any units.
    mask : array-like of bool
        Cadences allowed in the fits (e.g. ``quality == 0``). The models are
        still evaluated, and the correction applied, at every cadence.
    regressors : array-like, optional
        (n_cadences, n_regressors) short-timescale regressors, e.g. from
        `quaternion_regressors`. They are passed through `prepare_regressors`
        (long-timescale trends removed, standardized) unless ``prepared`` is
        True. Each orbit gets its own coefficients. If None, only the spline
        is removed.
    knot_spacing : float, 'bic' or None
        Approximate spacing of the spline knots in days, or ``'bic'`` to pick
        it per light curve with `choose_knot_spacing`. The default, None,
        means 1.5 days (as in Vanderburg et al. 2019) when ``restore_trend``
        is False and ``'bic'`` when ``restore_trend`` is True. With
        ``restore_trend=True`` the spline is multiplied back in, so it only
        cleans up the input to the decorrelation and short knots cannot remove
        transits from the output; see `correct_systematics` notes.
    gap : float
        Gaps in the data longer than this (days) start a new, independent
        spline segment.
    nsigma : float
        Clipping threshold for both fits.
    orbit_break : int, optional
        Index of the first cadence of the second orbit. Defaults to the
        largest gap in ``time``.
    restore_trend : bool
        If False (default), return the flattened light curve (long-timescale
        behaviour divided out), as in Vanderburg et al. (2019). If True,
        multiply the spline back in: the output is ``flux / systematics``,
        which keeps the stellar variability and transits and only removes the
        quaternion (pointing-jitter) systematics.
    prepared : bool
        Set True if ``regressors`` already came from `prepare_regressors`
        (lets callers reuse them across many light curves of one target).

    Returns
    -------
    corrected : np.ndarray
        Corrected flux, scaled to the median of ``flux``.
    info : dict
        ``spline`` and ``systematics`` models (both relative, ~1),
        ``knot_spacing`` used,
        ``spline_mask`` and ``decorrelation_mask`` (points used in each fit),
        and ``coefficients`` of the decorrelation.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(flux) & np.isfinite(time)
    if mask.sum() == 0:
        raise ValueError('No usable cadences in the light curve.')

    median = np.nanmedian(flux[mask])
    y = flux / median

    # --- 1. long timescales: robust basis spline -----------------------------
    if knot_spacing is None:
        knot_spacing = 'bic' if restore_trend else 1.5
    if knot_spacing == 'bic':
        knot_spacing = choose_knot_spacing(time, y, mask, gap=gap, nsigma=nsigma)
    basis = bspline_basis(time, knot_spacing=knot_spacing, gap=gap, mask=mask)
    spline_coeffs, spline_mask = iterative_lstsq(basis, y, mask, nsigma=nsigma)
    spline = basis @ spline_coeffs
    flat = y / spline

    # --- 2. short timescales: decorrelate against regressors -----------------
    systematics = np.ones_like(flat)
    decor_mask = mask.copy()
    coeffs = np.array([])
    if regressors is not None:
        if prepared:
            X = np.array(regressors, dtype=float)
        else:
            X = prepare_regressors(time, regressors, mask, gap=gap, nsigma=nsigma,
                                   knot_spacing=knot_spacing)
        has_info = np.any(X != 0, axis=1)   # all-zero rows: no quaternion data

        if orbit_break is None:
            orbit_break = int(np.argmax(np.diff(time))) + 1
        orbit = np.arange(len(time)) >= orbit_break
        design = [np.ones_like(flat)]
        for in_orbit in (~orbit, orbit):
            design.append(X * in_orbit[:, None])
        design = np.column_stack(design)
        # drop all-zero columns (e.g. an orbit with no data)
        design = design[:, np.any(design != 0, axis=0)]

        if np.sum(mask & has_info) > 2 * design.shape[1]:
            coeffs, decor_mask = iterative_lstsq(design, flat, mask & has_info, nsigma=nsigma)
            systematics = design @ coeffs
        else:
            warnings.warn('Regressors carry no usable information; only the spline was removed.')

    corrected = flat / systematics
    if restore_trend:
        corrected = corrected * spline

    info = {'spline': spline, 'systematics': systematics, 'spline_mask': spline_mask,
            'knot_spacing': knot_spacing,
            'decorrelation_mask': decor_mask, 'coefficients': coeffs}
    return corrected * median, info

"""Offline tests for eleanor.systematics and eleanor.quaternions (synthetic data only)."""
import numpy as np
import pytest
from astropy.io import fits

from eleanor.systematics import (bspline_basis, choose_knot_spacing, correct_systematics,
                                 iterative_lstsq, prepare_regressors, quaternion_regressors,
                                 segment_edges)
from eleanor.quaternions import bin_quaternions, quaternion_file


def two_orbit_time(cadence=1 / 48):
    """A TESS-like sector: two ~13-day orbits separated by a 1-day gap."""
    return np.concatenate((np.arange(0, 13, cadence), np.arange(14, 27, cadence)))


# --- spline basis -----------------------------------------------------------
def test_segments_split_at_gaps():
    t = two_orbit_time()
    edges = segment_edges(t, gap=0.5)
    assert len(edges) == 2
    assert t[edges[1][0]] == 14


def test_bspline_is_partition_of_unity_and_discontinuous_at_gap():
    t = two_orbit_time()
    B = bspline_basis(t, knot_spacing=1.5, gap=0.5)
    assert np.allclose(B.sum(axis=1), 1.0)
    # no basis function spans the gap between orbits
    first, second = t < 13.5, t > 13.5
    assert not np.any((np.abs(B[first]).sum(axis=0) > 0) & (np.abs(B[second]).sum(axis=0) > 0))
    # ~1.5-day knots: 13 days -> ~9 knots -> ~12 cubic basis functions per orbit
    assert 20 <= B.shape[1] <= 28


def test_spline_held_constant_beyond_masked_range():
    t = two_orbit_time()
    y = 1 + 0.01 * np.sin(t)
    mask = (t > 1) & (t < 26)              # flagged data at both ends
    B = bspline_basis(t, mask=mask)
    c, _ = iterative_lstsq(B, y, mask)
    model = B @ c
    assert np.allclose(model[t <= 1], model[np.argmax(t > 1)], atol=1e-6)
    assert np.all(np.abs(model - y)[mask] < 1e-3)


# --- least squares with clipping ---------------------------------------------
def test_iterative_lstsq_recovers_coefficients_despite_outliers():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2000, 2))
    A = np.column_stack((np.ones(2000), x))
    y = A @ np.array([1.0, 0.3, -0.2]) + rng.normal(0, 0.01, 2000)
    outliers = rng.choice(2000, 40, replace=False)
    y[outliers] += 1.0
    coeffs, used = iterative_lstsq(A, y, np.ones(2000, bool), nsigma=3)
    assert np.allclose(coeffs, [1.0, 0.3, -0.2], atol=2e-3)
    assert not used[outliers].any()
    assert used.sum() > 1900


# --- full correction ------------------------------------------------------------
def make_light_curve(seed=0, noise=2e-4):
    rng = np.random.default_rng(seed)
    t = two_orbit_time()
    jitter = rng.normal(size=(len(t), 2))                    # stand-in quaternion terms
    trend = 1 + 0.01 * np.sin(2 * np.pi * t / 9)             # slow, spline-like
    systematics = 1 + 1e-3 * jitter[:, 0] - 5e-4 * jitter[:, 1]
    flux = 1000 * trend * systematics * (1 + rng.normal(0, noise, len(t)))
    return t, flux, jitter, noise


def test_correction_removes_trend_and_jitter():
    t, flux, jitter, noise = make_light_curve()
    mask = np.ones(len(t), bool)
    corrected, info = correct_systematics(t, flux, mask, regressors=jitter)
    rel = corrected / np.median(corrected)
    assert np.std(rel) == pytest.approx(noise, rel=0.15)
    assert np.median(corrected) == pytest.approx(np.median(flux), rel=0.02)

    spline_only, _ = correct_systematics(t, flux, mask)
    assert np.std(spline_only / np.median(spline_only)) > 4 * noise


def test_restore_trend_keeps_long_timescale_signal():
    t, flux, jitter, _ = make_light_curve()
    kept, _ = correct_systematics(t, flux, np.ones(len(t), bool), regressors=jitter,
                                  restore_trend=True)
    trend = 1 + 0.01 * np.sin(2 * np.pi * t / 9)
    assert np.corrcoef(kept, trend)[0, 1] > 0.99


def test_flagged_cadences_are_ignored_by_the_fit():
    t, flux, jitter, noise = make_light_curve()
    mask = np.ones(len(t), bool)
    mask[100:110] = False
    flux[100:110] *= 0.5                     # garbage in flagged cadences
    corrected, info = correct_systematics(t, flux, mask, regressors=jitter)
    rel = corrected[mask] / np.median(corrected[mask])
    assert np.std(rel) == pytest.approx(noise, rel=0.15)
    assert not info['spline_mask'][100:110].any()


def test_extreme_regressors_at_flagged_cadences_are_clipped():
    t, flux, jitter, _ = make_light_curve()
    mask = np.ones(len(t), bool)
    mask[50] = False
    jitter[50] = 1e6                          # e.g. a momentum dump
    X = prepare_regressors(t, jitter, mask)
    assert np.abs(X[50]).max() <= np.abs(X[mask]).max()
    corrected, _ = correct_systematics(t, flux, mask, regressors=X, prepared=True)
    assert abs(corrected[50] / np.median(corrected) - 1) < 0.05


def test_bic_prefers_short_knots_for_fast_variability():
    t = two_orbit_time()
    rng = np.random.default_rng(3)
    mask = np.ones(len(t), bool)
    slow = 1 + 0.01 * np.sin(2 * np.pi * t / 9) + rng.normal(0, 1e-4, len(t))
    fast = 1 + 0.01 * np.sin(2 * np.pi * t / 1.2) + rng.normal(0, 1e-4, len(t))
    assert choose_knot_spacing(t, fast, mask) < choose_knot_spacing(t, slow, mask)


# --- quaternion features ------------------------------------------------------
def test_quaternion_regressor_shapes():
    n = 100
    stats = {k: np.random.default_rng(0).normal(size=(n, 3)) for k in ('mean', 'std', 'skew')}
    assert quaternion_regressors(stats, 'vanderburg2019').shape == (n, 2)
    assert quaternion_regressors(stats, 'qlp').shape == (n, 36)
    with pytest.raises(ValueError):
        quaternion_regressors(stats, 'nope')


def write_fake_quaternions(path, camera=2, seed=0):
    rng = np.random.default_rng(seed)
    qt = np.arange(0, 2, 2 / 86400)                       # 2 days at 2 s
    cols = [fits.Column(name='TIME', format='D', array=qt)]
    for i in (1, 2, 3, 4):
        cols.append(fits.Column(name='C{}_Q{}'.format(camera, i), format='D',
                                array=1e-4 * i + 1e-6 * rng.normal(size=len(qt))))
    hdus = [fits.PrimaryHDU()]
    for cam in (1, 2, 3, 4):
        table = fits.BinTableHDU.from_columns(cols if cam == camera else cols[:1])
        table.name = 'CAMERA{}'.format(cam)
        hdus.append(table)
    fits.HDUList(hdus).writeto(path)
    return qt, np.column_stack([c.array for c in cols[1:4]])


def test_bin_quaternions_matches_direct_computation(tmp_path):
    path = str(tmp_path / 'tess2018331094053_sector01-quat.fits')
    qt, q = write_fake_quaternions(path, camera=2)
    cadence = 30 / 1440
    tc = np.arange(0.1, 1.9, cadence) + 1 / 86400   # avoid edges landing exactly on a sample
    stats = bin_quaternions(path, 2, tc)
    for i in (0, 7, len(tc) - 1):
        inside = (qt >= tc[i] - cadence / 2) & (qt < tc[i] + cadence / 2)
        assert stats['n'][i] == inside.sum()
        assert np.allclose(stats['std'][i], q[inside].std(axis=0), rtol=1e-6)


def test_bin_quaternions_nan_where_no_samples(tmp_path):
    path = str(tmp_path / 'tess2018331094053_sector01-quat.fits')
    write_fake_quaternions(path, camera=2)
    stats = bin_quaternions(path, 2, np.array([1.0, 5.0]), exptime=30 / 1440)   # 5.0: no data
    assert np.all(np.isfinite(stats['std'][0])) and np.all(np.isnan(stats['std'][1]))


def test_quaternion_file_uses_cache_and_exact_sector(tmp_path):
    (tmp_path / 'tess2019227202023_sector10-quat.fits').write_bytes(b'')
    assert quaternion_file(1, directory=str(tmp_path), download=False) is None
    (tmp_path / 'tess2018331094053_sector01-quat.fits').write_bytes(b'')
    assert quaternion_file(1, directory=str(tmp_path), download=False).endswith('sector01-quat.fits')
    assert quaternion_file(10, directory=str(tmp_path), download=False).endswith('sector10-quat.fits')


def test_uninformative_regressors_fall_back_to_spline_only():
    t, flux, _, _ = make_light_curve()
    mask = np.ones(len(t), bool)
    spline_only, _ = correct_systematics(t, flux, mask)
    with pytest.warns(UserWarning, match='no usable information'):
        zeros, _ = correct_systematics(t, flux, mask, regressors=np.zeros((len(t), 3)))
    assert np.allclose(zeros, spline_only)


def test_restore_trend_defaults_to_bic_knots():
    t, flux, jitter, _ = make_light_curve()
    mask = np.ones(len(t), bool)
    _, flat = correct_systematics(t, flux, mask, regressors=jitter)
    _, kept = correct_systematics(t, flux, mask, regressors=jitter, restore_trend=True)
    _, forced = correct_systematics(t, flux, mask, regressors=jitter, restore_trend=True, knot_spacing=1.5)
    assert flat['knot_spacing'] == 1.5
    assert kept['knot_spacing'] in (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)   # chosen by BIC
    assert forced['knot_spacing'] == 1.5                                  # explicit value wins


def test_restore_trend_output_is_flux_over_systematics():
    t, flux, jitter, _ = make_light_curve()
    corrected, info = correct_systematics(t, flux, np.ones(len(t), bool), regressors=jitter,
                                          restore_trend=True)
    assert np.allclose(corrected, flux / info['systematics'] * 1.0, rtol=1e-10)

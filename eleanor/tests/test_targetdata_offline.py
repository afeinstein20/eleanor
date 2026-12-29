"""Tests of TargetData.get_lightcurve() and TargetData.corrected_flux() on
synthetic data. They need no network access: the TargetData object is built
by hand with the attributes these methods use."""
import numpy as np
from types import SimpleNamespace

from ..targetdata import TargetData


def make_targetdata(ncad=400, size=13, cutout=21, seed=42):
    """A TargetData object as left by __init__ for a TessCut (tc=True) source."""
    rng = np.random.default_rng(seed)
    data = TargetData.__new__(TargetData)
    data.source_info = SimpleNamespace(tc=True, tess_mag=10.0)
    data.aperture = None
    data.aperture_mode = 0
    data.regressors = None

    # two orbits with a gap in the middle
    time = np.arange(ncad) * 0.02
    time[ncad // 2:] += 1.0
    data.time = time
    data.quality = np.zeros(ncad, dtype=int)
    data.cal_cadences = (0, ncad)
    data.centroid_xs = np.zeros(ncad)
    data.centroid_ys = np.zeros(ncad)
    data.cbvs = np.zeros((ncad, 16))

    # cutout = star + uniform background b, with small pixel noise
    yy, xx = np.mgrid[:cutout, :cutout]
    c = cutout // 2
    star = 5000.0 * np.exp(-((xx - c)**2 + (yy - c)**2) / (2 * 1.2**2))
    b = 200.0 + 20.0 * np.sin(time / 0.7)
    raw = (star[None, :, :] + b[:, None, None]
           + rng.normal(0, 0.1, (ncad, cutout, cutout)))

    # as in get_tpf_from_postcard() for tc=True: the TPF is a view of the cutout
    lo, hi = c - size // 2, c + size // 2 + 1
    data.bkg_tpf = raw
    data.tpf = raw[:, lo:hi, lo:hi]
    data.tpf_err = rng.uniform(1.0, 3.0, data.tpf.shape)

    # background estimates: TPF level with a noise term eps, postcard level
    # such that the TPF-level light curve (tpf + flux_bkg - 2 tpf_flux_bkg)
    # is exactly free of it, so that get_lightcurve() selects 'TPF_LEVEL'
    eps = rng.normal(0, 30.0, ncad)
    data.tpf_flux_bkg = b + eps
    data.flux_bkg = b + 2 * eps

    data.tpf_star_x = data.tpf_star_y = size // 2
    data.create_apertures(size, size)
    return data


def test_flux_err_weighted_aperture():
    """For F = sum_i w_i f_i the variance is sum_i w_i**2 sigma_i**2."""
    data = make_targetdata()
    rng = np.random.default_rng(1)
    weights = rng.uniform(0.0, 1.0, data.tpf.shape[1:])
    weights[0, :] = 0.0
    data.get_lightcurve(aperture=weights)

    expected = np.sqrt(np.sum(data.tpf_err**2 * weights**2, axis=(1, 2)))
    np.testing.assert_allclose(data.flux_err, expected, rtol=1e-12)


def test_flux_err_binary_aperture_unchanged():
    data = make_targetdata()
    ap = np.zeros(data.tpf.shape[1:])
    ap[4:9, 4:9] = 1.0
    data.get_lightcurve(aperture=ap)

    expected = np.sqrt(np.sum(data.tpf_err[:, 4:9, 4:9]**2, axis=(1, 2)))
    np.testing.assert_allclose(data.flux_err, expected, rtol=1e-12)


def test_repeated_get_lightcurve_tc():
    """A second get_lightcurve() call with the same aperture must give the
    same light curve and must not change the cutout (bkg_tpf)."""
    data = make_targetdata()
    cutout_before = data.bkg_tpf.copy()

    data.get_lightcurve()
    assert data.bkg_type == 'TPF_LEVEL'
    raw1 = data.raw_flux.copy()
    corr1 = data.corr_flux.copy()
    tpf1 = data.tpf.copy()
    np.testing.assert_array_equal(data.bkg_tpf, cutout_before)

    data.get_lightcurve(aperture=data.aperture)
    np.testing.assert_allclose(data.raw_flux, raw1, rtol=1e-12)
    np.testing.assert_allclose(data.corr_flux, corr1, rtol=1e-10)
    np.testing.assert_allclose(data.tpf, tpf1, rtol=1e-12)
    np.testing.assert_array_equal(data.bkg_tpf, cutout_before)


def test_corrected_flux_with_nan():
    """A non-finite cadence in the input flux must not raise and must not
    affect the correction of the other cadences."""
    data = make_targetdata()
    rng = np.random.default_rng(3)
    flux = 1000.0 + rng.normal(0, 1.0, len(data.time))
    bkg = data.flux_bkg

    ref = data.corrected_flux(flux=flux, bkg=bkg)

    flux_nan = flux.copy()
    flux_nan[50] = np.nan
    corr = data.corrected_flux(flux=flux_nan, bkg=bkg)

    assert corr.shape == flux.shape
    assert np.isnan(corr[50])
    good = np.arange(len(flux)) != 50
    assert np.all(np.isfinite(corr[good]))
    # cadence 50 is in the first orbit; the second orbit is unchanged up to
    # the median of the input flux, which corrected_flux() adds back
    s = data.find_break()
    np.testing.assert_allclose(corr[s:] - np.nanmedian(flux_nan),
                               ref[s:] - np.median(flux), atol=1e-8)

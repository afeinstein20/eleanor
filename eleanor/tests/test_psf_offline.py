"""Offline tests of TargetData.psf_lightcurve() on synthetic data."""
import numpy as np
import pytest

from ..targetdata import TargetData


def star(shape, x0, y0, sigma=0.8):
    y, x = np.mgrid[:shape[0], :shape[1]]
    g = np.exp(-((x - x0)**2 + (y - y0)**2) / (2 * sigma**2))
    return g / g.sum()


def moffat_star(shape, x0, y0, a=0.5, c=0.5, beta=2.5):
    y, x = np.mgrid[:shape[0], :shape[1]]
    m = 1.0 / (1.0 + a * (x - x0)**2 + c * (y - y0)**2) ** beta
    return m / m.sum()


@pytest.mark.parametrize(
    "shape, nstars",
    [((13, 13), 1), ((13, 13), 2), ((13, 13), 3), ((9, 21), 1)],
)
def test_psf_lightcurve_recovers_flux(shape, nstars):
    rng = np.random.default_rng(0)
    ncad = 5
    flux = 5000.0 * (1 + 0.1 * np.arange(ncad))
    x0, y0 = shape[1] // 2, shape[0] // 2
    tpf = 100.0 + flux[:, None, None] * star(shape, x0 + 0.2, y0 - 0.1)
    kwargs = {}
    if nstars == 2:
        tpf = tpf + 3000.0 * star(shape, x0 + 3.2, y0 - 0.1)
        kwargs = dict(xc=[x0, x0 + 3], yc=[y0, y0])
    elif nstars == 3:
        tpf = tpf + 3000.0 * star(shape, x0 + 3.2, y0 - 0.1)
        tpf = tpf + 2000.0 * star(shape, x0 - 2.8, y0 + 2.9)
        kwargs = dict(xc=[x0, x0 + 3, x0 - 3], yc=[y0, y0, y0 + 3])

    data = TargetData.__new__(TargetData)
    data.tpf = tpf + rng.normal(0, 1.0, tpf.shape)
    data.tpf_err = np.ones_like(tpf)
    data.flux_bkg = np.full(ncad, 100.0)
    data.psf_lightcurve(nstars=nstars, **kwargs)

    np.testing.assert_allclose(data.psf_flux, flux, rtol=5e-3)
    np.testing.assert_allclose(data.psf_bkg, 100.0, atol=0.5)
    np.testing.assert_allclose(data.psf_x, 0.2, atol=0.01)
    np.testing.assert_allclose(data.psf_y, -0.1, atol=0.01)
    np.testing.assert_allclose(data.psf_a, 1 / (2 * 0.8**2), rtol=0.02)
    assert np.all(data.psf_a > 0) and np.all(data.psf_c > 0)
    assert np.all(data.psf_b**2 < data.psf_a * data.psf_c)
    if nstars >= 2:
        np.testing.assert_allclose(data.all_psf[:, 1], 3000.0, rtol=5e-3)
    if nstars == 3:
        np.testing.assert_allclose(data.all_psf[:, 2], 2000.0, rtol=1e-2)


def test_psf_lightcurve_moffat():
    rng = np.random.default_rng(1)
    ncad = 3
    shape = (13, 13)
    flux = np.array([4000.0, 4500.0, 5000.0])
    tpf = 80.0 + flux[:, None, None] * moffat_star(shape, 6.1, 5.9, a=0.6, c=0.6, beta=2.5)

    data = TargetData.__new__(TargetData)
    data.tpf = tpf + rng.normal(0, 0.5, tpf.shape)
    data.tpf_err = np.ones_like(tpf)
    data.flux_bkg = np.full(ncad, 80.0)
    data.psf_lightcurve(model="Moffat")

    np.testing.assert_allclose(data.psf_flux, flux, rtol=1e-2)
    np.testing.assert_allclose(data.psf_bkg, 80.0, atol=0.5)
    assert hasattr(data, "psf_beta")
    np.testing.assert_allclose(data.psf_beta, 2.5, rtol=0.05)


def test_psf_lightcurve_err_arr_and_ignore_pixels():
    rng = np.random.default_rng(2)
    ncad = 3
    shape = (9, 21)
    flux = np.array([5000.0, 5200.0, 4800.0])
    # target at (x=10, y=4), bright neighbor at (x=3, y=4)
    tpf = (
        100.0
        + flux[:, None, None] * star(shape, 10.0, 4.0)
        + 20000.0 * star(shape, 3.0, 4.0)
    )
    user_err = np.full_like(tpf, 2.0)
    user_err_orig = user_err.copy()

    data = TargetData.__new__(TargetData)
    data.tpf = tpf + rng.normal(0, 0.5, tpf.shape)
    data.tpf_err = np.ones_like(tpf)
    data.flux_bkg = np.full(ncad, 100.0)
    data.psf_lightcurve(err_arr=user_err, ignore_pixels=15)

    np.testing.assert_array_equal(user_err, user_err_orig)
    np.testing.assert_allclose(data.psf_flux, flux, rtol=2e-2)
    np.testing.assert_allclose(data.psf_bkg, 100.0, atol=5.0)

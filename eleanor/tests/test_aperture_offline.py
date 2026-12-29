"""Aperture geometry, centroids and aperture selection on synthetic data."""
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from .. import targetdata
from .test_targetdata_offline import make_targetdata


def test_custom_aperture_default_is_centered():
    data = make_targetdata()
    data.tpf = np.ones((3, 9, 21))
    data.custom_aperture(shape="circle", r=2)
    y, x = np.mgrid[:9, :21]
    assert np.sum(x * data.aperture) / data.aperture.sum() == pytest.approx(10)
    assert np.sum(y * data.aperture) / data.aperture.sum() == pytest.approx(4)


def test_center_of_mass_x_is_column():
    data = make_targetdata()
    y, x = np.mgrid[:13, :13]
    data.tpf = np.exp(-((x - 8)**2 + (y - 5)**2) / 2.0)[None]
    data.aperture = np.ones((13, 13))
    data.center_of_mass()
    assert data.x_com[0] == pytest.approx(8, abs=1e-6)
    assert data.y_com[0] == pytest.approx(5, abs=1e-6)


def test_cal_cadences_are_cadence_numbers(monkeypatch):
    data = make_targetdata()
    data.quality[:100] = 128
    data.cal_cadences = (250, 350)
    seen = []
    monkeypatch.setattr(data, "corrected_flux", lambda flux=None, bkg=None: np.arange(400.0))
    monkeypatch.setattr(targetdata, "get_flattened_sigma", lambda y: seen.append(y) or 1.0)
    data.all_apertures = data.all_apertures[:1]
    data.get_lightcurve()
    np.testing.assert_array_equal(seen[0], np.arange(250.0, 350.0))


def test_bright_star_uses_large_aperture():
    data = make_targetdata()
    data.source_info.tess_mag = 6.0
    data.aperture_mode = 2          # set by get_tpf_from_postcard() for Tmag < 8.2
    data.get_lightcurve()
    assert data.aperture_size >= 15


def test_custom_aperture_keeps_background_choice():
    ap = np.zeros((13, 13))
    ap[5:8, 5:8] = 1.0
    types = []
    for mode in (0, 1):
        data = make_targetdata()
        data.aperture_mode = mode
        data.get_lightcurve(aperture=ap)
        types.append(data.bkg_type)
    assert types[0] == types[1] == "TPF_LEVEL"


@pytest.mark.parametrize("height, width", [(21, 13), (13, 21)])
def test_nonsquare_tpf_centered_star_keeps_aperture_mode(height, width):
    yy, xx = np.mgrid[:31, :31]
    star = 100.0 + 5000.0 * np.exp(-((xx - 15)**2 + (yy - 15)**2) / (2 * 1.2**2))
    flux = np.broadcast_to(star, (5, 31, 31)).copy()
    source = SimpleNamespace(tc=True, tess_mag=10.0, contratio=0.0, postcard_path="none")
    data = targetdata.TargetData.__new__(targetdata.TargetData)
    data.source_info = source
    data.aperture_mode = 0
    data.pointing_model = None
    data.post_obj = SimpleNamespace(
        flux=flux, flux_err=np.ones_like(flux), dimensions=flux.shape,
        header=fits.Header(), time=np.arange(5, dtype=float),
    )
    data.get_tpf_from_postcard((0.0, 0.0), None, height, width, 31, True, source)
    assert data.aperture_mode == 0


def test_ccd_corner_empty_rows_and_cols_keeps_apertures():
    data = make_targetdata()
    data.tpf = data.tpf.copy()
    data.tpf[:, :2, :] = 0.0
    data.tpf[:, :, :2] = 0.0
    data.create_apertures(13, 13)
    assert np.all(data.all_apertures.sum(axis=(1, 2)) > 0)
    assert np.all(data.all_apertures[:, :2, :] == 0)
    assert np.all(data.all_apertures[:, :, :2] == 0)

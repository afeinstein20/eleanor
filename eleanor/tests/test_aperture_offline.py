"""Aperture geometry, centroids and aperture selection on synthetic data."""
import numpy as np
import pytest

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

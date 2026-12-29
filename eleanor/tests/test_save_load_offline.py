"""Round trip of TargetData.save() and TargetData.load()."""
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from ..targetdata import TargetData
from .test_targetdata_offline import make_targetdata


def make_saveable():
    data = make_targetdata()
    n = len(data.time)
    data.source_info = SimpleNamespace(
        tc=True, tess_mag=10.0, tic=1, tic_version=1, gaia=1, sector=1, camera=1, chip=1,
        position_on_chip=[1, 1], postcard="p", postcard_path="p", coords=(1.0, 1.0),
        local=False, cutout=None, eleanorpath=".")
    data.post_obj = SimpleNamespace(header=fits.Header())
    data.cen_x = data.cen_y = 0
    data.barycorr = data.x_com = data.y_com = np.zeros(n)
    data.ffiindex = np.arange(n)
    data.pca_flux = data.psf_flux = None
    return data


def check(data, tmp_path):
    data.save(output_fn="x.fits", directory=str(tmp_path))
    new = TargetData.__new__(TargetData)
    new.source_info = data.source_info
    new.load(directory=str(tmp_path), fn="x.fits")
    np.testing.assert_array_equal(new.aperture_names, data.aperture_names)
    assert new.best_ind == data.best_ind
    np.testing.assert_allclose(new.aperture, data.aperture)
    np.testing.assert_allclose(new.all_apertures, data.all_apertures)
    np.testing.assert_allclose(new.all_raw_flux, data.all_raw_flux)
    np.testing.assert_allclose(new.all_raw_flux[new.best_ind], new.raw_flux)


@pytest.mark.filterwarnings("ignore")
def test_round_trip(tmp_path):
    data = make_saveable()
    assert len(set(data.aperture_names)) == len(data.aperture_names)
    data.get_lightcurve()
    check(data, tmp_path)


@pytest.mark.filterwarnings("ignore")
def test_round_trip_custom_aperture(tmp_path):
    data = make_saveable()
    data.get_lightcurve()
    ap = np.zeros(data.tpf.shape[1:])
    ap[5:8, 5:8] = 0.5
    data.get_lightcurve(aperture=ap)
    check(data, tmp_path)


@pytest.mark.filterwarnings("ignore")
def test_save_lite_custom_aperture(tmp_path):
    data = make_saveable()
    data.get_lightcurve()
    ap = np.zeros(data.tpf.shape[1:])
    ap[5:8, 5:8] = 0.5
    data.get_lightcurve(aperture=ap)
    data.save(output_fn="lite.fits", directory=str(tmp_path), lite=True)
    new = TargetData.__new__(TargetData)
    new.source_info = data.source_info
    new.load(directory=str(tmp_path), fn="lite.fits")
    np.testing.assert_array_equal(new.aperture_names, ["custom"])
    np.testing.assert_allclose(new.aperture, ap)

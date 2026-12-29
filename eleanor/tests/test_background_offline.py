"""TessCut (tc=True) light curves subtract each background level exactly once
and save() records the total background once for TPF_LEVEL."""
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from .test_targetdata_offline import make_targetdata


@pytest.mark.parametrize("level", ["TPF_LEVEL", "PC_LEVEL"])
def test_tesscut_background_subtracted_once(level):
    data = make_targetdata()
    if level == "PC_LEVEL":
        data.flux_bkg, data.tpf_flux_bkg = data.tpf_flux_bkg, data.flux_bkg
    raw = data.tpf.copy()
    data.get_lightcurve()
    assert data.bkg_type == level
    bkg = data.tpf_flux_bkg if level == "TPF_LEVEL" else data.flux_bkg
    expected = np.sum((raw - bkg[:, None, None]) * data.aperture, axis=(1, 2))
    np.testing.assert_allclose(data.raw_flux, expected, rtol=1e-10)


@pytest.mark.filterwarnings("ignore")
def test_saved_flux_bkg_not_doubled_for_tpf_level(tmp_path):
    data = make_targetdata()
    n = len(data.time)
    data.source_info = SimpleNamespace(
        tc=True, tess_mag=10.0, tic=1, tic_version=1, gaia=1, sector=1,
        camera=1, chip=1, position_on_chip=[1, 1], postcard="p",
        postcard_path="p", coords=(1.0, 1.0), local=False, cutout=None,
        eleanorpath=".",
    )
    data.post_obj = SimpleNamespace(header=fits.Header())
    data.cen_x = data.cen_y = 0
    data.barycorr = data.x_com = data.y_com = np.zeros(n)
    data.ffiindex = np.arange(n)
    data.pca_flux = data.psf_flux = None
    data.get_lightcurve()
    assert data.bkg_type == "TPF_LEVEL"
    data.save(output_fn="tpf_bkg.fits", directory=str(tmp_path))
    saved_bkg = fits.getdata(tmp_path / "tpf_bkg.fits", 1)["FLUX_BKG"]
    np.testing.assert_allclose(saved_bkg, data.tpf_flux_bkg, rtol=1e-6)

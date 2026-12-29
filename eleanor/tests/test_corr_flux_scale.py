"""corr_flux must not depend on a constant offset of the raw flux."""
import numpy as np

from .test_targetdata_offline import make_targetdata


def test_corr_flux_scale_faint_and_negative():
    data = make_targetdata()
    rng = np.random.default_rng(2)
    ap = np.zeros(data.tpf.shape[1:])
    ap[4:9, 4:9] = 1.0
    signal = rng.normal(0, 10.0, len(data.time))
    base = np.zeros_like(data.tpf)
    base[:, 6, 6] = signal
    bkg = data.flux_bkg
    for level in [1000.0, 1.0, -1000.0]:     # bright, median << scatter, negative
        data.tpf = base.copy()
        data.tpf[:, 6, 6] += level
        data.flux_bkg = data.tpf_flux_bkg = np.zeros_like(bkg)
        data.get_lightcurve(aperture=ap)
        ref = data.corrected_flux(flux=data.raw_flux)
        np.testing.assert_allclose(data.corr_flux, ref, atol=1e-6)

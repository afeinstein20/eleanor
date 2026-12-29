"""Offline tests of Visualize (Gaia overlay and pixel_by_pixel masking)."""
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS

from .. import visualize as vis_mod
from ..visualize import Visualize
from .test_targetdata_offline import make_targetdata

matplotlib.use("Agg")


def test_gaia_overlay_applies_proper_motion(monkeypatch):
    import matplotlib.pyplot as plt
    from astroquery.vizier import Vizier
    ra, dec, pm = 68.95971, -64.02704, 5000.0       # mas/yr
    w = WCS(naxis=2)
    w.wcs.crpix, w.wcs.crval = [7, 7], [ra, dec]
    w.wcs.cdelt = [-21 / 3600.0, 21 / 3600.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    time = Time([2457206.375 + 3652.5], format="jd")    # 10 yr after J2015.5
    tpf = SimpleNamespace(ra=ra, dec=dec, shape=(1, 13, 13), wcs=w, column=0, row=0, time=time)
    tab = Table({"RA_ICRS": [ra], "DE_ICRS": [dec], "Gmag": [10.0], "pmRA": [pm], "pmDE": [pm]})
    monkeypatch.setattr(Vizier, "query_region", lambda *args, **kwargs: {"I/345/gaia2": tab})
    vis = Visualize.__new__(Visualize)
    vis.obj = SimpleNamespace(source_info=SimpleNamespace(tic=1, tc=True))
    _, ax = plt.subplots()
    vis.add_gaia_figure_elements(ax, tpf=tpf)
    x, y = ax.collections[1].get_offsets()[0]
    plt.close("all")
    assert x == pytest.approx(6 - 50 / 21, abs=0.01)    # 50 arcsec east (RA to the left)
    assert y == pytest.approx(6 + 50 / 21, abs=0.01)


@pytest.mark.parametrize("data_type", ["periodogram", "amplitude"])
def test_pixel_by_pixel_applies_quality_mask(data_type, monkeypatch):
    import matplotlib.pyplot as plt
    data = make_targetdata()
    data.lite = False
    data.quality[100:160] = 128
    data.get_lightcurve()
    n_good = int((data.quality == 0).sum())
    vis = Visualize(data)

    seen_lengths = []
    if data_type == "periodogram":
        orig_ls = vis_mod.LombScargle

        def wrapped_ls(t, y, *args, **kwargs):
            seen_lengths.append(len(t))
            return orig_ls(t, y, *args, **kwargs)

        monkeypatch.setattr(vis_mod, "LombScargle", wrapped_ls)
    else:
        orig_lc = vis_mod.lk.LightCurve

        def wrapped_lc(*args, **kwargs):
            seen_lengths.append(len(kwargs["time"]))
            return orig_lc(*args, **kwargs)

        monkeypatch.setattr(vis_mod.lk, "LightCurve", wrapped_lc)

    vis.pixel_by_pixel(colrange=[5, 7], rowrange=[5, 7], data_type=data_type)
    plt.close("all")
    assert seen_lengths and set(seen_lengths) == {n_good}

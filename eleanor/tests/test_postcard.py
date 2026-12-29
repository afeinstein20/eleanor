"""Offline tests of the TessCut postcard."""
import matplotlib
import numpy as np
from astropy.io import fits
from astropy.table import Table

from .. import postcard

matplotlib.use("Agg")


def make_postcard(ny=25, nx=31):
    flux = np.random.default_rng(0).uniform(1, 2, (4, ny, nx)).astype("f4")
    hdu = fits.BinTableHDU.from_columns([
        fits.Column("FLUX", "{}E".format(ny * nx), dim="({},{})".format(nx, ny), array=flux)])
    hdu.header.update({"1CRV4P": 923, "2CRV4P": 1080, "RA_OBJ": 1.0, "DEC_OBJ": 2.0})
    return postcard.Postcard_tesscut([fits.PrimaryHDU(), hdu]), flux


def test_positions():
    p, _ = make_postcard()
    assert p.origin_xy == (923, 1080)
    assert p.center_xy == (923 + 15, 1080 + 12)


def test_plot_shows_one_frame():
    p, flux = make_postcard()
    ax = p.plot(frame=2)
    np.testing.assert_array_equal(ax.images[0].get_array(), flux[2])
    assert ax.xaxis.get_major_formatter()(0, 0) == "923"


def test_find_sources(monkeypatch):
    # column names as returned by Mast.Tic.Crossmatch
    table = Table({"MatchID": ["1"], "MatchRa": [1.0], "MatchDEC": [2.0],
                   "pmRA": [0.0], "pmDEC": [0.0], "Tmag": [10.0]})
    monkeypatch.setattr(postcard, "crossmatch_by_position", lambda *args: table)
    p, _ = make_postcard()
    assert p.find_sources()["RA"][0] == 1.0

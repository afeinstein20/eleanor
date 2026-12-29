"""Quality flags of the FFI cadences (no network)."""
import numpy as np
import pytest
from astropy.io import fits

from ..postcard import calc_quality
from ..update import Update


def make_quality_inputs(tmp_path, sector):
    path = tmp_path / ".eleanor" / "metadata" / "s{0:04d}".format(sector)
    path.mkdir(parents=True)
    short = 1418.0 + np.arange(6000) * 2 / 1440.0
    qual = np.zeros(6000, dtype=int)
    qual[50] = 16                       # not applied to the FFIs
    fits.BinTableHDU.from_columns([
        fits.Column("TIME", "D", array=short),
        fits.Column("QUALITY", "J", array=qual),
    ]).writeto(path / "target_s{0:04d}.fits".format(sector))
    time = 1418.1 + np.arange(300) * 0.0208
    flux = np.ones((300, 4))
    flux[10] = 0.0                      # no data
    hdu = [None, fits.BinTableHDU.from_columns([
        fits.Column("TIME", "D", array=time),
        fits.Column("FLUX", "4E", array=flux),
    ])]
    return path, time, hdu


@pytest.mark.parametrize("sector", [4, 30])
def test_calc_quality_own_flags_are_kept(sector, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    _, time, hdu = make_quality_inputs(tmp_path, sector)
    q = calc_quality(hdu, sector)
    junk = (time > 1420) & (time < 1424)
    assert np.all(q[junk] == 131072)
    assert q[10] == 131072
    assert np.count_nonzero(q) == junk.sum() + 1


@pytest.mark.parametrize("sector", [4, 30])
def test_update_get_quality_own_flags_are_kept(sector, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    path, time, hdu = make_quality_inputs(tmp_path, sector)
    upd = Update.__new__(Update)
    upd.sector = sector
    upd.metadata_path = str(path)
    upd.cutout = hdu
    upd.get_quality()
    q = np.loadtxt(path / "quality_s{0:04d}.txt".format(sector), dtype=int)
    junk = (time > 1420) & (time < 1424)
    assert np.all(q[junk] == 131072)
    assert q[10] == 131072
    assert np.count_nonzero(q) == junk.sum() + 1

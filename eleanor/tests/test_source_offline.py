"""Source and multi_sectors() without network access."""
import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits

import eleanor.source as src

RADEC = (72.84156, -68.08482)


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(src, "coords_from_name", lambda name: RADEC)
    monkeypatch.setattr(src, "tic_from_coords", lambda c: (1, [10.0], 0.0, 1, 0.0))
    monkeypatch.setattr(src, "gaia_from_coords", lambda c: 1)
    monkeypatch.setattr(src, "Update", lambda sector: None)
    monkeypatch.setattr(src.Source, "locate_with_tesscut", lambda self: None)


def test_multi_sectors_by_name(offline):
    assert [s.sector for s in src.multi_sectors([1, 2], name="star")] == [1, 2]


def test_mixed_int_float_coords(offline):
    assert src.Source(coords=(72.84156, -68), sector=1).sector == 1


@pytest.mark.parametrize("size", [31, np.int64(31), 31 * u.pix, (31, 31)])
def test_search_tesscut_sizes(offline, tmp_path, size):
    s = src.Source(coords=RADEC, sector=1)
    s.tesscut_size = size
    c = SkyCoord(*RADEC, unit="deg")
    assert s.search_tesscut(str(tmp_path), c) is None
    fn = tmp_path / "tess-s0001-{}-{}_72.841560_-68.084820_31x31_astrocut.fits".format(s.camera, s.chip)
    fn.touch()
    assert s.search_tesscut(str(tmp_path), c) == str(fn)


def test_position_on_chip_is_the_target(monkeypatch, tmp_path):
    hdu = fits.BinTableHDU.from_columns([
        fits.Column("FLUX", "775E", dim="(31,25)", array=np.zeros((2, 25, 31)))])
    hdu.header["1CRV4P"], hdu.header["2CRV4P"] = 923, 1080
    fn = str(tmp_path / "cut.fits")
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(fn)
    s = src.Source.__new__(src.Source)
    s.coords, s.postcard_path = RADEC, str(tmp_path)
    monkeypatch.setattr(s, "search_tesscut", lambda *a: fn)
    s.locate_with_tesscut()
    np.testing.assert_array_equal(s.position_on_chip, [923 + 15, 1080 + 12])

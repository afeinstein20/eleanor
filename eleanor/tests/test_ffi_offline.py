"""Offline tests of the FFI helpers."""
import importlib
import os
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from astropy.table import Table

ffi_mod = importlib.import_module("eleanor.ffi")


def test_sort_by_date(tmp_path):
    index = [9998, 9999, 10000, 10001]
    paths = []
    for i, idx in enumerate(index):
        hdu = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU()])
        hdu[0].header["FFIINDEX"] = idx
        hdu[1].header["DATE-OBS"] = "2018-07-25T1{}:00:00".format(i)
        paths.append(str(tmp_path / "f{}.fits".format(9 - i)))
        hdu.writeto(paths[-1])
    f = ffi_mod.ffi(1, 1, 1)
    f.local_paths = np.array(paths[::-1])
    f.sort_by_date()
    assert list(f.ffiindex) == index
    assert list(f.local_paths) == paths


def test_download_ffis_joins_path(tmp_path, monkeypatch):
    def fake_get(url):
        if url.endswith("1-1/"):
            return SimpleNamespace(text='<a href="tess1-s0001-1-1-0120-s_ffic.fits">x</a>')
        if "2018" in url:
            return SimpleNamespace(text='<a href="206/">x</a>')
        return SimpleNamespace(text='<a href="2018/">x</a>')

    orig_bs = ffi_mod.BeautifulSoup
    monkeypatch.setattr(ffi_mod, "BeautifulSoup", lambda text, *a, **kw: orig_bs(text, "html.parser"))
    monkeypatch.setattr(ffi_mod.requests, "get", fake_get)
    monkeypatch.setattr(ffi_mod.os, "system", lambda cmd: 0)
    f = ffi_mod.ffi(1, 1, 1)
    f.download_ffis(download_dir=str(tmp_path))
    expected = os.path.join(str(tmp_path), "tess1-s0001-1-1-0120-s_ffic.fits")
    assert list(f.local_paths) == [expected]


def test_set_quality_flags(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    start = 1325 + np.arange(n) / 48.0
    start[n // 2:] += 1
    time = np.arange(1324.9, 1328, 2 / 1440.0)
    fn = str(tmp_path / "sc.fits")
    fits.BinTableHDU.from_columns([
        fits.Column("TIME", "D", array=time), fits.Column("TIMECORR", "E", array=0 * time),
        fits.Column("QUALITY", "J", array=np.full(len(time), 4))]).writeto(fn)
    rows = [np.eye(3).ravel() + np.r_[np.zeros(6), 0.1 * rng.normal(size=2), 0] for _ in range(n)]
    flags = ffi_mod.set_quality_flags(start, start + 1 / 48.0, fn, 1, 1, 1, pm=Table(rows=rows))
    assert len(flags) == n
    assert np.all(flags & 4)

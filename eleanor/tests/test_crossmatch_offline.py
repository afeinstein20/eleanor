"""Offline test of Crossmatch.two_minute(download=True)."""
from types import SimpleNamespace

import lightkurve as lk
import numpy as np

from .. import crossmatch as cm_mod
from ..crossmatch import Crossmatch


def test_two_minute_download_returns_lightcurves(monkeypatch):
    class FakeTPF:
        def to_lightcurve(self):
            return lk.LightCurve(time=np.arange(5.0), flux=np.ones(5))

    class FakeSearchResult(list):
        def download_all(self):
            return lk.collections.TargetPixelFileCollection([FakeTPF(), FakeTPF()])

    monkeypatch.setattr(cm_mod, "search_targetpixelfile", lambda *a, **kw: FakeSearchResult([1, 2]))
    obj = SimpleNamespace(source_info=SimpleNamespace(tic=123, sector=1, camera=1, chip=1))
    res = Crossmatch(obj).two_minute(download=True)
    assert isinstance(res, list)
    assert len(res) == 2
    assert all(isinstance(lc, lk.LightCurve) for lc in res)

"""TargetData.stitch() on synthetic objects."""
from types import SimpleNamespace

import numpy as np

from ..targetdata import TargetData


def obj(sector, level):
    return SimpleNamespace(source_info=SimpleNamespace(sector=sector), time=np.full(5, float(sector)),
                           quality=np.zeros(5), corr_flux=np.full(5, level), raw_flux=np.full(5, level),
                           flux_err=np.full(5, 0.01 * level))


def test_stitch_normalizes_errors_and_sorts():
    objects = [obj(3, 200.0), obj(1, 50.0), obj(1, 70.0)]
    t, f, q, e = TargetData.stitch(None, objects)
    np.testing.assert_array_equal(t, np.repeat([1.0, 1.0, 3.0], 5))
    np.testing.assert_allclose(f, 1.0)
    np.testing.assert_allclose(e, 0.01)

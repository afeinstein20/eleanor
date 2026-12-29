"""Aperture geometry, centroids and aperture selection on synthetic data."""
import numpy as np
import pytest

from .test_targetdata_offline import make_targetdata


def test_custom_aperture_default_is_centered():
    data = make_targetdata()
    data.tpf = np.ones((3, 9, 21))
    data.custom_aperture(shape="circle", r=2)
    y, x = np.mgrid[:9, :21]
    assert np.sum(x * data.aperture) / data.aperture.sum() == pytest.approx(10)
    assert np.sum(y * data.aperture) / data.aperture.sum() == pytest.approx(4)

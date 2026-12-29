"""CBVs of Sector 65, camera 4, CCD 4, which has fewer cadences than the other CCDs."""
from types import SimpleNamespace

import numpy as np

from ..targetdata import TargetData


def test_sector65_camera4_ccd4(tmp_path):
    full = np.random.default_rng(0).normal(size=(11758, 16)).round(4)
    short = np.vstack([full[:6448], full[7910:]])
    fn = tmp_path / "metadata" / "s0065" / "cbv_components_s0065_0004_0004.txt"
    fn.parent.mkdir(parents=True)
    data = TargetData.__new__(TargetData)
    data.source_info = SimpleNamespace(eleanorpath=str(tmp_path), sector=65, camera=4, chip=4)
    data.tpf = np.zeros((len(short), 1, 1))
    data.time = np.arange(len(short))
    for matrix in (full, short):    # sector-wide file, or already regenerated for this CCD
        np.savetxt(fn, matrix, fmt="%.4f")
        data.get_cbvs()
        np.testing.assert_allclose(data.cbvs, short)

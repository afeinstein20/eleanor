"""Download, cache and bin TESS spacecraft quaternions.

Quaternion files are published per sector on MAST at
https://archive.stsci.edu/missions/tess/engineering/ as
``tess<yyyydddhhmmss>_sector<NN>-quat.fits``. Each file has one table per
camera (``CAMERA1``-``CAMERA4``) sampled every 2 seconds, with ``TIME`` in
TJD on the spacecraft clock (i.e. *not* barycentred towards any target) and
the camera-frame quaternions ``C<cam>_Q1`` ... ``C<cam>_Q4``.

The files are large (~450 MB per sector), so each one is downloaded once and
cached in ``~/.eleanor/quaternions``.
"""
import os
import re
import glob
import shutil
import tempfile
import warnings
import urllib.request

import numpy as np
from astropy.io import fits

__all__ = ['quaternion_dir', 'quaternion_file', 'bin_quaternions']

QUATERNION_URL = 'https://archive.stsci.edu/missions/tess/engineering/'

def quaternion_dir():
    """Directory where quaternion files are cached (created if needed)."""
    path = os.path.join(os.path.expanduser('~'), '.eleanor', 'quaternions')
    os.makedirs(path, exist_ok=True)
    return path


def _sector_pattern(sector):
    # matches sector01 / sector1 / sector100, but not sector10 when sector=1
    return re.compile(r'tess\d{13}_sector0*%d-quat\.fits' % int(sector))


def quaternion_file(sector, directory=None, download=True):
    """Path to the quaternion file for ``sector``, downloading it if needed.

    Returns None if the file is not cached and cannot be downloaded.
    """
    directory = directory or quaternion_dir()
    pattern = _sector_pattern(sector)

    cached = sorted(f for f in glob.glob(os.path.join(directory, '*-quat.fits'))
                    if pattern.fullmatch(os.path.basename(f)))
    if cached:
        return cached[-1]
    if not download:
        return None

    try:
        with urllib.request.urlopen(QUATERNION_URL, timeout=60) as resp:
            listing = resp.read().decode('utf-8', errors='replace')
    except OSError as err:
        warnings.warn('Could not reach {} to find quaternions for sector {}: {}'
                      .format(QUATERNION_URL, sector, err))
        return None

    names = sorted(set(m.group(0) for m in pattern.finditer(listing)))
    if not names:
        warnings.warn('No quaternion file for sector {} on MAST.'.format(sector))
        return None
    name = names[-1]

    target = os.path.join(directory, name)
    print('Downloading TESS quaternions for sector {} (~450 MB, once per sector) '
          'to {}'.format(sector, target))
    fd, tmp = tempfile.mkstemp(dir=directory, suffix='.part')
    try:
        with os.fdopen(fd, 'wb') as out, \
                urllib.request.urlopen(QUATERNION_URL + name, timeout=600) as resp:
            shutil.copyfileobj(resp, out, length=1 << 20)
        os.replace(tmp, target)      # only complete files get the final name
    except OSError as err:
        if os.path.exists(tmp):
            os.remove(tmp)
        warnings.warn('Downloading quaternions for sector {} failed: {}'.format(sector, err))
        return None
    return target


def bin_quaternions(path, camera, time, exptime=None):
    """Per-cadence statistics of the camera quaternions.

    Parameters
    ----------
    path : str
        Quaternion file (see `quaternion_file`).
    camera : int
        TESS camera (1-4).
    time : array-like
        Mid-exposure times in TJD on the *spacecraft* clock, i.e. eleanor's
        ``TargetData.time - TargetData.barycorr``.
    exptime : float, optional
        Length of each cadence in days. Defaults to the median spacing of
        ``time`` (30, 10 or 200/60 minutes depending on the sector).

    Returns
    -------
    dict with ``mean``, ``std`` and ``skew`` (each (n_cadences, 3) for
    Q1, Q2, Q3) and ``n`` (number of 2-s samples per cadence). Cadences with
    fewer than 10 samples are NaN.
    """
    time = np.asarray(time, dtype=float)
    if exptime is None:
        exptime = np.nanmedian(np.diff(time))

    with fits.open(path, memmap=True) as hdul:
        data = hdul['CAMERA{}'.format(int(camera))].data
        qt = np.array(data['TIME'], dtype=float)
        q = np.column_stack([np.array(data['C{}_Q{}'.format(int(camera), i)], dtype=float)
                             for i in (1, 2, 3)])

    good = np.isfinite(qt) & np.all(np.isfinite(q), axis=1)
    qt, q = qt[good], q[good]
    order = np.argsort(qt)
    qt, q = qt[order], q[order]
    q = q - np.median(q, axis=0)          # keeps the moment sums well conditioned

    # cumulative sums give every cadence's moments without a Python loop
    zeros = np.zeros((1, 3))
    s1 = np.vstack((zeros, np.cumsum(q, axis=0)))
    s2 = np.vstack((zeros, np.cumsum(q ** 2, axis=0)))
    s3 = np.vstack((zeros, np.cumsum(q ** 3, axis=0)))

    lo = np.searchsorted(qt, time - exptime / 2)
    hi = np.searchsorted(qt, time + exptime / 2)
    n = (hi - lo).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        m1 = (s1[hi] - s1[lo]) / n[:, None]
        m2 = (s2[hi] - s2[lo]) / n[:, None]
        m3 = (s3[hi] - s3[lo]) / n[:, None]
        var = np.clip(m2 - m1 ** 2, 0, None)
        std = np.sqrt(var)
        skew = (m3 - 3 * m1 * var - m1 ** 3) / std ** 3

    bad = n < 10
    for arr in (m1, std, skew):
        arr[bad] = np.nan
    return {'mean': m1, 'std': std, 'skew': skew, 'n': n.astype(int)}

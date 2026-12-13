import functools

import numpy as np
import pytest
import requests
from astropy.coordinates import SkyCoord

import eleanor.source as src
from eleanor.source import Source, multi_sectors

pytestmark = pytest.mark.network

# Real catalog values for the test target (MAST TIC v8 / Gaia), checked 2026-12-13.
TIC = 29987116
GAIA = 4661582921250838912
COORDS = (72.8415645936521, -68.0848185495485)   # RA, Dec [deg] from the TIC
TMAG = 17.2395
COORD_TOL = 1e-4                                 # deg (~0.4"); TIC vs Gaia epoch differ slightly
NAME = "WASP-100"                                # a named star, for the SIMBAD path

LOOKUPS = ["coords_from_tic", "tic_from_coords", "gaia_from_coords",
           "coords_from_gaia", "coords_from_name"]
_cache = {}


def _service_down(exc):
    """True for errors that mean a remote catalog is unavailable."""
    if isinstance(exc, (requests.ConnectionError, requests.Timeout, ConnectionError, TimeoutError)):
        return True
    return type(exc).__name__ in {"DALServiceError", "RemoteServiceError", "HTTPError"}


def _cached_real(name, func):
    """Wrap a real lookup: cache it for the session, skip the test on outages."""
    @functools.wraps(func)
    def wrapper(arg):
        key = (name, tuple(np.atleast_1d(arg).tolist()))
        if key not in _cache:
            try:
                _cache[key] = func(arg)
            except Exception as exc:
                if _service_down(exc):
                    pytest.skip(f"{name}: remote service unavailable ({type(exc).__name__})")
                raise
        return _cache[key]
    return wrapper


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Real lookups (cached); Update and TessCut disabled; ~/.eleanor kept
    inside a temporary directory."""
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in LOOKUPS:
        monkeypatch.setattr(src, name, _cached_real(name, getattr(src, name)))
    monkeypatch.setattr(src, "Update", lambda sector: None)
    monkeypatch.setattr(src.Source, "locate_with_tesscut", lambda self: None)


# --- how the target is identified -------------------------------------------
@pytest.mark.parametrize("kwargs", [
    {"tic": TIC},
    {"gaia": GAIA},
    {"coords": COORDS},
    {"coords": SkyCoord(*COORDS, unit="deg")},
], ids=["tic", "gaia", "coords", "skycoord"])
def test_resolves_identifiers(env, kwargs):
    s = Source(**kwargs)
    assert s.tic == TIC
    assert s.gaia == GAIA
    assert s.coords == pytest.approx(COORDS, abs=COORD_TOL)
    assert s.tess_mag == pytest.approx(TMAG, abs=1e-3)


def test_resolves_name(env):
    # No fixed TIC for the name: check SIMBAD's position and the TIC agree.
    s = Source(name=NAME)
    tic_coords = src.coords_from_tic(s.tic)[0]
    assert tic_coords == pytest.approx(s.coords, abs=5 / 3600)   # within 5"
    assert s.gaia is not None


def test_requires_an_identifier(env):
    with pytest.raises(AssertionError, match="must be given"):
        Source()


def test_rejects_bad_coords(env):
    with pytest.raises(AssertionError, match="invalid coords"):
        Source(coords=("64", "-60"))


# --- multi_sectors ----------------------------------------------------------
@pytest.mark.parametrize("sectors, found", [
    ([1, 14], [1]),       # TIC 29987116 was observed in sector 1 but not 14
    ([14, 32], []),       # observed in neither
])
def test_multi_sectors_skips_unobserved(env, sectors, found):
    with pytest.warns(UserWarning, match="Only {} targets".format(len(found))):
        objs = multi_sectors(sectors, tic=TIC)
    assert [o.sector for o in objs] == found


def test_multi_sectors_rejects_int(env):
    with pytest.raises(TypeError):
        multi_sectors(1, tic=TIC)


# --- one fully real end-to-end check (pointing, Update, TessCut) --------------
@pytest.mark.slow
def test_real_source_single_sector():
    s = Source(tic=TIC, sector=1)
    assert s.sector == 1
    assert s.camera in (1, 2, 3, 4) and s.chip in (1, 2, 3, 4)

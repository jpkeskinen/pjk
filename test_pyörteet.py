#!/usr/bin/env python3
"""Characterization tests for pyörteet modules.

Uses small in-memory xarray Datasets to verify that key functions
produce deterministic outputs.  These tests catch regressions
introduced by the refactor without requiring real PALM data files.
"""

import numpy as np
import pytest
import xarray as xr
from scipy.ndimage import label


# ---------------------------------------------------------------------------
# Synthetic dataset factory
# ---------------------------------------------------------------------------

def _make_staggered_ds(nx=6, ny=6, nz=4, nt=2, dx=2.0, uval=1.0, vval=0.5, wval=0.0):
    """Creates a minimal PALM-like staggered Dataset for unit tests.

    Dimensions:
        u : (time, zu_3d, y,  xu)   – u on x-staggered grid
        v : (time, zu_3d, yv, x)    – v on y-staggered grid
        w : (time, zw_3d, y,  x)    – w on z-staggered grid

    All velocity components are filled with constant scalars (uval, vval, wval).
    time steps are [0.0, 1.0] s, grid spacing is dx everywhere.
    """
    x    = np.arange(nx, dtype=float) * dx
    xu   = x + dx / 2
    y    = np.arange(ny, dtype=float) * dx
    yv   = y + dx / 2
    zu   = np.arange(nz, dtype=float) * dx + dx / 2
    zw   = zu - dx / 2
    time = np.arange(nt, dtype=float)

    def _fill(shape, val):
        return np.full(shape, val, dtype=np.float32)

    ds = xr.Dataset(
        {
            'u': xr.DataArray(
                _fill((nt, nz, ny, nx), uval),
                dims=['time', 'zu_3d', 'y', 'xu'],
                coords={'time': time, 'zu_3d': zu, 'y': y, 'xu': xu,
                        'x': ('xu', x), 'yv': ('y', yv), 'zw_3d': ('zu_3d', zw)},
            ),
            'v': xr.DataArray(
                _fill((nt, nz, nx, ny), vval),
                dims=['time', 'zu_3d', 'yv', 'x'],
                coords={'time': time, 'zu_3d': zu, 'yv': yv, 'x': x,
                        'xu': ('x', xu), 'y': ('yv', y), 'zw_3d': ('zu_3d', zw)},
            ),
            'w': xr.DataArray(
                _fill((nt, nz, ny, nx), wval),
                dims=['time', 'zw_3d', 'y', 'x'],
                coords={'time': time, 'zw_3d': zw, 'y': y, 'x': x,
                        'xu': ('x', xu), 'yv': ('y', yv), 'zu_3d': ('zw_3d', zu)},
            ),
        }
    )
    # Expose cell-centre coords directly on the dataset so that .x etc. work
    ds = ds.assign_coords(x=('xu', x)) if 'x' not in ds.coords else ds
    ds = ds.assign_coords({'x': x, 'y': y, 'zu_3d': zu,
                           'xu': xu, 'yv': yv, 'zw_3d': zw})
    return ds


# ---------------------------------------------------------------------------
# Tests for pyörteet_tunnistus
# ---------------------------------------------------------------------------

class TestHarvennus:
    """Tests for the harvennus() filtering function."""

    def test_removes_small_components(self):
        """harvennus should delete connected components smaller than the threshold."""
        from pyörteet_tunnistus import harvennus
        # Create a label field with two components: one small (3 points), one large (8 points)
        la = np.zeros((4, 4), dtype=int)
        la[0, 0] = 1; la[0, 1] = 1; la[0, 2] = 1          # small (3)
        la[2, 0] = 2; la[2, 1] = 2; la[2, 2] = 2
        la[3, 0] = 2; la[3, 1] = 2; la[3, 2] = 2
        la[2, 3] = 2; la[3, 3] = 2                          # large (8)
        la_fil, nf = harvennus(la, 5)
        # Only the 8-point component should survive
        assert nf == 1
        assert np.count_nonzero(la_fil) == 8

    def test_keeps_all_when_threshold_is_zero(self):
        """harvennus with threshold 0 should keep all non-background cells."""
        from pyörteet_tunnistus import harvennus
        la = np.array([[1, 0], [0, 2]], dtype=int)
        la_fil, nf = harvennus(la, 0)
        assert nf == 2

    def test_returns_background_when_all_small(self):
        """If all components are below threshold, result should be all zeros."""
        from pyörteet_tunnistus import harvennus
        la = np.array([[1, 0], [0, 2]], dtype=int)
        la_fil, nf = harvennus(la, 5)
        assert nf == 0
        assert la_fil.sum() == 0


class TestLaskePyörremäärät:
    """Tests for the laske_pyörremäärät() counting function."""

    def test_single_vortex_above_threshold(self):
        """A single Q-positive blob should give count=1 above its minimum value."""
        from pyörteet_tunnistus import laske_pyörremäärät
        Q_data = np.zeros((4, 4, 4))
        Q_data[1:3, 1:3, 1:3] = 2.0   # cube of Q=2 in the middle
        QQ = xr.DataArray(Q_data)
        kynnykset, lkm = laske_pyörremäärät(QQ, askel=0.5)
        # At threshold Q=0 there should be at least one vortex
        idx0 = 0  # first threshold close to 0
        assert lkm[idx0] >= 1
        # At threshold Q=3 (above 2.0) there should be 0 vortices
        kynnykset2, lkm2 = laske_pyörremäärät(QQ, kynnykset=np.array([3.0]))
        assert lkm2[0] == 0

    def test_custom_thresholds(self):
        """When custom kynnykset are provided, they should be used verbatim."""
        from pyörteet_tunnistus import laske_pyörremäärät
        Q_data = np.ones((3, 3, 3)) * 1.5
        QQ = xr.DataArray(Q_data)
        custom = np.array([0.5, 1.0, 2.0])
        k_out, lkm = laske_pyörremäärät(QQ, kynnykset=custom)
        np.testing.assert_array_equal(k_out, custom)
        # Entire field is above 0.5 and 1.0 → 1 blob; above 2.0 → 0
        assert lkm[0] == 1
        assert lkm[1] == 1
        assert lkm[2] == 0


class TestEtsiAlueenPyörteet:
    """Tests for etsi_alueen_pyörteet()."""

    def test_finds_label_in_region(self):
        """A label that falls inside the bounding box should be returned."""
        from pyörteet_tunnistus import etsi_alueen_pyörteet
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 2.0, 3.0])
        zu = np.array([0.5, 1.5])
        Pn = np.zeros((2, 4, 4), dtype=int)
        # Label 1 at (zu=0.5, y=1, x=1)
        Pn[0, 1, 1] = 1
        # Label 2 at (zu=0.5, y=3, x=3) – outside the sub-region
        Pn[0, 3, 3] = 2
        QD = xr.DataArray(np.zeros_like(Pn, dtype=float),
                          coords={'zu_3d': zu, 'y': y, 'x': x},
                          dims=['zu_3d', 'y', 'x'])
        alue = (0.0, 2.0, 0.0, 2.0, 0.0, 1.0)
        result = etsi_alueen_pyörteet(Pn, QD, alue)
        assert 1 in result
        assert 2 not in result


# ---------------------------------------------------------------------------
# Tests for pyörteet_ominaisuudet
# ---------------------------------------------------------------------------

class TestLaskeTilavuus:
    """Tests for laske_tilavuus()."""

    def test_uniform_cube_volume(self):
        """A 2×2×2 vortex with dx=dy=1 and dz=1 should have volume=8."""
        from pyörteet_ominaisuudet import laske_tilavuus
        maski = np.zeros((3, 4, 4), dtype=bool)
        maski[0:2, 1:3, 1:3] = True   # 2×2×2 = 8 grid points
        zu = np.array([0.5, 1.5, 2.5])
        konteksti = {'maski': maski, 'dx': 1.0, 'dy': 1.0, 'zu': zu}
        vol = laske_tilavuus(konteksti)
        assert vol == pytest.approx(8.0, rel=1e-6)

    def test_empty_mask_zero_volume(self):
        """An all-False mask should give volume=0."""
        from pyörteet_ominaisuudet import laske_tilavuus
        maski = np.zeros((3, 3, 3), dtype=bool)
        zu = np.array([0.0, 1.0, 2.0])
        konteksti = {'maski': maski, 'dx': 1.0, 'dy': 1.0, 'zu': zu}
        assert laske_tilavuus(konteksti) == pytest.approx(0.0)

    def test_single_cell_volume(self):
        """A single voxel at the only z-level should have volume = dx*dy*dz."""
        from pyörteet_ominaisuudet import laske_tilavuus
        maski = np.zeros((2, 2, 2), dtype=bool)
        maski[0, 0, 0] = True
        zu = np.array([0.5, 2.0])    # dz = 1.5 for index 0
        konteksti = {'maski': maski, 'dx': 2.0, 'dy': 3.0, 'zu': zu}
        expected = 2.0 * 3.0 * 1.5
        assert laske_tilavuus(konteksti) == pytest.approx(expected, rel=1e-6)


class TestLaskeKineettinen:
    """Tests for laske_kineettinen_energia()."""

    def test_uniform_velocity(self):
        """Uniform velocity (u=1, v=1, w=0) over a 2-cell vortex should give KE = 2*0.5*2."""
        from pyörteet_ominaisuudet import laske_kineettinen_energia
        maski = np.zeros((2, 2, 2), dtype=bool)
        maski[0, 0, 0] = True
        maski[0, 0, 1] = True
        u_cc = np.ones((2, 2, 2))
        v_cc = np.ones((2, 2, 2))
        w_cc = np.zeros((2, 2, 2))
        konteksti = {'maski': maski, 'u_cc': u_cc, 'v_cc': v_cc, 'w_cc': w_cc}
        ke = laske_kineettinen_energia(konteksti)
        # KE = sum(0.5*(u^2 + v^2 + w^2)) over 2 cells = 2 * 0.5 * 2 = 2.0
        assert ke == pytest.approx(2.0, rel=1e-6)

    def test_empty_returns_nan(self):
        """An empty vortex mask should return NaN."""
        from pyörteet_ominaisuudet import laske_kineettinen_energia
        maski = np.zeros((2, 2, 2), dtype=bool)
        konteksti = {'maski': maski, 'u_cc': np.zeros((2, 2, 2)),
                     'v_cc': np.zeros((2, 2, 2)), 'w_cc': np.zeros((2, 2, 2))}
        assert np.isnan(laske_kineettinen_energia(konteksti))


class TestOminaisuudetRegisteri:
    """Tests for the OMINAISUUDET registry and laske_pyörteen_ominaisuudet wrapper."""

    def test_registry_has_expected_keys(self):
        """OMINAISUUDET should contain entries for tilavuus, pituus, kineettinen_energia."""
        from pyörteet_ominaisuudet import OMINAISUUDET
        avaimet = [o.avain for o in OMINAISUUDET]
        for key in ('tilavuus', 'pituus', 'paksuus', 'kineettinen_energia',
                    'pyörteysmagnituudi', 'helisiteetti'):
            assert key in avaimet, f'Missing registry key: {key}'

    def test_laske_pyörteen_ominaisuudet_returns_expected_keys(self):
        """laske_pyörteen_ominaisuudet must return all registry keys with funktio != None."""
        from pyörteet_ominaisuudet import OMINAISUUDET, laske_pyörteen_ominaisuudet
        ds = _make_staggered_ds(nx=4, ny=4, nz=3, nt=1)
        maski = np.zeros((3, 4, 4), dtype=bool)
        maski[0:2, 1:3, 1:3] = True
        ds_stagn = xr.Dataset(
            {v: ds[v].isel(time=0).reset_coords(drop=True) for v in ['u', 'v', 'w']}
        )
        konteksti = {
            'maski': maski,
            'dx': 2.0, 'dy': 2.0,
            'x': ds.coords['x'].values,
            'y': ds.coords['y'].values,
            'zu': ds.coords['zu_3d'].values,
            'u_cc': np.ones((3, 4, 4)),
            'v_cc': np.ones((3, 4, 4)) * 0.5,
            'w_cc': np.zeros((3, 4, 4)),
            'ds_stagn': ds_stagn,
        }
        omn = laske_pyörteen_ominaisuudet(konteksti)
        for o in OMINAISUUDET:
            if o.funktio is not None:
                assert o.avain in omn, f'Missing output key: {o.avain}'
        # Centroid helpers must also be present
        assert '_kesk_x' in omn
        assert '_kesk_y' in omn
        assert '_kesk_z' in omn


# ---------------------------------------------------------------------------
# Tests for pyörteet_seuranta
# ---------------------------------------------------------------------------

class TestSijaintiJaNopeus:
    """Tests for sijainti_ja_nopeus()."""

    def test_single_label_position(self):
        """sijainti_ja_nopeus should return the mean position of the labeled vortex."""
        from pyörteet_seuranta import sijainti_ja_nopeus
        x  = np.array([0.0, 1.0, 2.0])
        y  = np.array([0.0, 1.0, 2.0])
        zu = np.array([0.5, 1.5])
        # Simple uniform velocity dataset
        shape = (2, 3, 3)
        u_data = np.ones(shape)
        v_data = np.zeros(shape)
        w_data = np.zeros(shape)
        xrds = xr.Dataset({
            'u': xr.DataArray(u_data, dims=['zu_3d', 'y', 'x'],
                              coords={'zu_3d': zu, 'y': y, 'x': x}),
            'v': xr.DataArray(v_data, dims=['zu_3d', 'y', 'x'],
                              coords={'zu_3d': zu, 'y': y, 'x': x}),
            'w': xr.DataArray(w_data, dims=['zu_3d', 'y', 'x'],
                              coords={'zu_3d': zu, 'y': y, 'x': x}),
        })
        # Label 1 at (z=0, y=1, x=1) – single cell
        la = np.zeros(shape, dtype=int)
        la[0, 1, 1] = 1
        xrpi = xr.DataArray(la, dims=['zu_3d', 'y', 'x'],
                             coords={'zu_3d': zu, 'y': y, 'x': x})
        uxk, uxma, uxmi, uvk = sijainti_ja_nopeus(xrds, xrpi, 1)
        assert uxk[0] == pytest.approx(1.0)   # x centroid
        assert uxk[1] == pytest.approx(1.0)   # y centroid
        assert uxk[2] == pytest.approx(0.5)   # z centroid
        assert uvk[0] == pytest.approx(1.0)   # u mean
        assert uvk[1] == pytest.approx(0.0)   # v mean


# ---------------------------------------------------------------------------
# Integration test: pyörteet re-export shim
# ---------------------------------------------------------------------------

class TestPyörteetReexport:
    """Verifies that 'import pyörteet' exposes all expected public names."""

    def test_public_names_available(self):
        """All functions documented in pyörteet public API must be importable."""
        import pyörteet as pr  # noqa: F401
        required = [
            'tarkista_syötetiedosto', 'harvennus', 'laske_pyörremäärät',
            'laske_pyörrenopeudet', 'etsi_alueen_pyörteet',
            'sijainti_ja_nopeus', 'etsi_edellinen', 'EnnusteTulos',
            'Ominaisuus', 'OMINAISUUDET',
            'laske_tilavuus', 'laske_pituus', 'laske_paksuus',
            'laske_kineettinen_energia', 'laske_pyörteysmagnituudi',
            'laske_pyörteen_ominaisuudet', 'laske_johdetut_ominaisuudet',
            'piirra_ominaisuudet',
            'PAKOLLISET_MUUTTUJAT', 'PAKOLLISET_KOORDINAATIT',
        ]
        for name in required:
            assert hasattr(pr, name), f'pyörteet is missing: {name}'

    def test_harvennus_via_pr(self):
        """Calling pr.harvennus should work and match direct import."""
        import pyörteet as pr
        from pyörteet_tunnistus import harvennus
        la = np.array([[1, 1, 0], [0, 0, 2], [0, 0, 2]], dtype=int)
        a, na = pr.harvennus(la, 1)
        b, nb = harvennus(la, 1)
        np.testing.assert_array_equal(a, b)
        assert na == nb

    def test_constants_match(self):
        """PAKOLLISET_MUUTTUJAT exposed by pyörteet should equal the submodule's value."""
        import pyörteet as pr
        from pyörteet_tunnistus import PAKOLLISET_MUUTTUJAT
        assert pr.PAKOLLISET_MUUTTUJAT == PAKOLLISET_MUUTTUJAT

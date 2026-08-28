#!/usr/bin/env python3
"""Vortex backward-tracking by two-step prediction-and-matching.

This module implements:
- sijainti_ja_nopeus: position and velocity of a labeled vortex
- etsi_edellinen: main tracking function (backward in time)

etsi_edellinen is decomposed into single-purpose helpers:
  _vortex_bbox       — bounding box of a labeled vortex
  _subset_domain     — extract a domain slice from PALM data
  _subset_pyörre     — extract vortex field sub-region
  _interpoloi_cc     — interpolate staggered velocities to cell centres
  _backadvect        — back-/forward-advect a position by ½Δt
  _ref_ominaisuudet  — compute reference vortex properties for matching
  _ennusta_taaksepäin — Step 1: back-advect current vortex; returns EnnusteTulos or edge code
  _kandidaatit_alueelta — Step 2a: identify candidate vortices in search region
  _laske_etäisyydet  — Step 2b: score candidates by forward-advected distance
  _kand_ominaisuudet — Step 2c: compute geometric properties for top-N candidates
  _suhde             — relative deviation helper used in scoring
  _pisteytä_kandidaatit — Step 2d: final multi-criteria scoring → best label
"""

from typing import NamedTuple

import numpy as np
import xarray as xr
from scipy.ndimage import label

from kentta import Q
from pyörteet_tunnistus import harvennus
from pyörteet_ominaisuudet import laske_pyörteen_ominaisuudet


# ---------------------------------------------------------------------------
# Typed result container
# ---------------------------------------------------------------------------

class EnnusteTulos(NamedTuple):
    """Back-advected properties of the current vortex; used for candidate matching."""
    xk1:     np.ndarray   # predicted centre at previous timestep
    xma1:    np.ndarray   # predicted bbox max
    xmi1:    np.ndarray   # predicted bbox min
    xd:      np.ndarray   # vortex size (xma1 - xmi1), used to expand the search region
    dt:      float        # timestep duration (s)
    tilavuus: float       # reference volume (m³)
    pituus:   float       # reference centerline length (m)
    ke:       float       # reference kinetic energy (m² s⁻²)
    vort:     float       # reference vorticity magnitude (s⁻¹)


# ---------------------------------------------------------------------------
# sijainti_ja_nopeus
# ---------------------------------------------------------------------------

def sijainti_ja_nopeus(xrds, xrpi, pin):
    '''Computes vortex centre position and mean velocity from a labeled field.

    Args:
        xrds: xarray Dataset, velocity components (u, v, w) at cell centres.
              Must have dimensions (zu_3d, y, x).
        xrpi: xarray DataArray, labeled vortex field (label values identify vortices).
        pin:  int, label of the vortex to analyse.

    Returns:
        uxk:  numpy array [x_mean, y_mean, z_mean], centre-of-mass position (m)
        uxma: numpy array [x_max, y_max, z_max], bounding-box maximum (m)
        uxmi: numpy array [x_min, y_min, z_min], bounding-box minimum (m)
        uvk:  numpy array [u_mean, v_mean, w_mean], mean velocity (m/s)
    '''
    u_da  = xrds['u']
    dims  = u_da.dims
    shape = u_da.shape
    mask  = xrpi.squeeze().values == pin

    def _bc(arr, dim_name):
        '''Broadcasts a 1-D coordinate array to the full 3-D grid shape.'''
        ax = dims.index(dim_name)
        s  = [1] * len(dims)
        s[ax] = len(arr)
        return np.broadcast_to(arr.reshape(s), shape)

    x_sel  = _bc(xrds['x'].values,      'x')[mask]
    y_sel  = _bc(xrds['y'].values,      'y')[mask]
    zu_sel = _bc(xrds['zu_3d'].values, 'zu_3d')[mask]
    u_sel  = u_da.values[mask]
    v_sel  = xrds['v'].values[mask]
    w_sel  = xrds['w'].values[mask]

    uxk  = np.array([np.nanmean(x_sel),  np.nanmean(y_sel),  np.nanmean(zu_sel)])
    uxma = np.array([np.nanmax(x_sel),   np.nanmax(y_sel),   np.nanmax(zu_sel)])
    uxmi = np.array([np.nanmin(x_sel),   np.nanmin(y_sel),   np.nanmin(zu_sel)])
    uvk  = np.array([np.nanmean(u_sel),  np.nanmean(v_sel),  np.nanmean(w_sel)])
    return uxk, uxma, uxmi, uvk


# ---------------------------------------------------------------------------
# Domain-boundary helper
# ---------------------------------------------------------------------------

def _reuna_suunta(ds_palm, failed_dims, pos):
    '''Generates edge-direction code when vortex moves outside domain boundaries.

    Direction codes:
        L = Left  (x < x_mid)    I = Right (x >= x_mid)
        E = East  (y < y_mid)    P = West  (y >= y_mid)
        A = Below (z < z_mid)    Y = Above (z >= z_mid)

    Args:
        ds_palm:     xarray Dataset, original PALM data (provides domain extents).
        failed_dims: list of dimension names that exceeded the domain boundary.
        pos:         numpy array [x, y, z], vortex position at failure.

    Returns:
        str: Concatenation of directional letters, e.g. 'LY'.
    '''
    x_mid = (float(ds_palm.x.values[0]) + float(ds_palm.x.values[-1])) / 2
    y_mid = (float(ds_palm.y.values[0]) + float(ds_palm.y.values[-1])) / 2
    z_mid = (float(ds_palm.zu_3d.values[0]) + float(ds_palm.zu_3d.values[-1])) / 2
    kirjaimet = []
    for dim in failed_dims:
        if dim in ('x', 'xu'):
            k = 'L' if pos[0] < x_mid else 'I'
        elif dim in ('y', 'yv'):
            k = 'E' if pos[1] < y_mid else 'P'
        elif dim in ('zu_3d', 'zw_3d'):
            k = 'A' if pos[2] < z_mid else 'Y'
        else:
            continue
        if k not in kirjaimet:
            kirjaimet.append(k)
    return ''.join(kirjaimet)


# ---------------------------------------------------------------------------
# Step-1 prediction helpers
# ---------------------------------------------------------------------------

def _vortex_bbox(ds_pyörre, i_pyörre):
    '''Returns the axis-aligned bounding box of a labeled vortex.

    Returns: (x_min, x_max, y_min, y_max, z_min, z_max)
    '''
    mask = ds_pyörre.squeeze() == i_pyörre
    x_min = float(ds_pyörre.x.where(mask.any(('y', 'zu_3d'))).min(skipna=True))
    x_max = float(ds_pyörre.x.where(mask.any(('y', 'zu_3d'))).max(skipna=True))
    y_min = float(ds_pyörre.y.where(mask.any(('x', 'zu_3d'))).min(skipna=True))
    y_max = float(ds_pyörre.y.where(mask.any(('x', 'zu_3d'))).max(skipna=True))
    z_min = float(ds_pyörre.zu_3d.where(mask.any(('x', 'y'))).min(skipna=True))
    z_max = float(ds_pyörre.zu_3d.where(mask.any(('x', 'y'))).max(skipna=True))
    return x_min, x_max, y_min, y_max, z_min, z_max


def _subset_domain(ds_palm, aika, bbox):
    '''Extracts a spatial slice from ds_palm at the given timestep.

    bbox: (x_min, x_max, y_min, y_max, z_min, z_max)
    Returns: computed xarray Dataset subset (staggered grid)
    '''
    x_min, x_max, y_min, y_max, z_min, z_max = bbox
    return ds_palm.isel(time=aika).sel(
        x=slice(x_min, x_max),   xu=slice(x_min, x_max),
        y=slice(y_min, y_max),   yv=slice(y_min, y_max),
        zu_3d=slice(z_min, z_max), zw_3d=slice(z_min, z_max),
    ).compute()


def _subset_pyörre(ds_pyörre, bbox):
    '''Extracts the vortex-field sub-region matching a spatial bounding box.'''
    x_min, x_max, y_min, y_max, z_min, z_max = bbox
    return ds_pyörre.squeeze().sel(
        x=slice(x_min, x_max),
        y=slice(y_min, y_max),
        zu_3d=slice(z_min, z_max),
    )


def _interpoloi_cc(ds_stag):
    '''Interpolates staggered velocity components (u on xu, v on yv, w on zw_3d)
    to cell-centre coordinates (x, y, zu_3d).

    Returns: xarray Dataset with u, v, w on cell-centre grid.
    '''
    return xr.Dataset(
        {v: ds_stag[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}
    ).interp(
        xu=xr.DataArray(ds_stag.x.values, dims='x'),
        yv=xr.DataArray(ds_stag.y.values, dims='y'),
        zw_3d=xr.DataArray(ds_stag.zu_3d.values, dims='zu_3d'),
    )


def _backadvect(xk0, xma0, xmi0, vk0, dt):
    '''Advects position and bounding box backward by half a timestep.

    Returns: (xk1, xma1, xmi1, xd) where xd = bbox size.
    '''
    xk1  = xk0  - 0.5 * vk0 * dt
    xma1 = xma0 - 0.5 * vk0 * dt
    xmi1 = xmi0 - 0.5 * vk0 * dt
    return xk1, xma1, xmi1, xma1 - xmi1


def _ref_ominaisuudet(dsi, vox_sub, ds_sub, i_pyörre):
    '''Computes reference geometric/physical properties for the current vortex.

    Returns: (tilavuus, pituus, ke, vort) as floats.
    '''
    x_ref = ds_sub.coords['x'].values
    y_ref = ds_sub.coords['y'].values
    zu_ref = ds_sub.coords['zu_3d'].values
    konteksti = {
        'maski':    (vox_sub.values == i_pyörre).astype(bool),
        'dx':       float(x_ref[1] - x_ref[0]) if len(x_ref) > 1 else 1.0,
        'dy':       float(y_ref[1] - y_ref[0]) if len(y_ref) > 1 else 1.0,
        'x': x_ref, 'y': y_ref, 'zu': zu_ref,
        'u_cc': dsi['u'].values,
        'v_cc': dsi['v'].values,
        'w_cc': dsi['w'].values,
        'ds_stagn': xr.Dataset({v: ds_sub[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}),
    }
    omn = laske_pyörteen_ominaisuudet(konteksti)
    return (
        omn.get('tilavuus',            float('nan')),
        omn.get('pituus',              float('nan')),
        omn.get('kineettinen_energia', float('nan')),
        omn.get('pyörteysmagnituudi',  float('nan')),
    )


def _ennusta_taaksepäin(ds_palm, ds_pyörre, i_pyörre, aika):
    '''Step 1: Back-advects the current vortex to the previous timestep.

    Returns EnnusteTulos on success, or an edge-direction string if the vortex
    is at the domain boundary.
    '''
    dt   = float(ds_palm.time.isel(time=aika).data - ds_palm.time.isel(time=aika-1).data)
    bbox = _vortex_bbox(ds_pyörre, i_pyörre)
    ds_sub = _subset_domain(ds_palm, aika, bbox)
    failed = [d for d in ('x', 'xu', 'y', 'yv', 'zu_3d', 'zw_3d') if ds_sub.sizes.get(d, 0) < 2]
    if failed:
        pos = np.array([(bbox[0]+bbox[1])/2, (bbox[2]+bbox[3])/2, (bbox[4]+bbox[5])/2])
        return _reuna_suunta(ds_palm, failed, pos)
    dsi     = _interpoloi_cc(ds_sub)
    vox_sub = _subset_pyörre(ds_pyörre, bbox)
    xk0, xma0, xmi0, vk0 = sijainti_ja_nopeus(dsi, vox_sub, i_pyörre)
    xk1, xma1, xmi1, xd  = _backadvect(xk0, xma0, xmi0, vk0, dt)
    props = _ref_ominaisuudet(dsi, vox_sub, ds_sub, i_pyörre)
    return EnnusteTulos(xk1, xma1, xmi1, xd, dt, *props)


# ---------------------------------------------------------------------------
# Step-2 candidate helpers
# ---------------------------------------------------------------------------

def _kandidaatit_alueelta(ds_palm, ennuste, aika, Qa, Q_koko):
    '''Step 2a: Identifies candidate vortices in the search region.

    The search region is the predicted bounding box expanded by one vortex
    size (ennuste.xd) in each direction.

    Returns: (ds_alue, QD, Pn, Pl, ds_int, ds_p2) or an edge-direction string.
    '''
    xmi1, xma1, xd = ennuste.xmi1, ennuste.xma1, ennuste.xd
    ds_alue = ds_palm.isel(time=aika-1).sel(
        x=slice(xmi1[0]-xd[0], xma1[0]+xd[0]),
        xu=slice(xmi1[0]-xd[0], xma1[0]+xd[0]),
        y=slice(xmi1[1]-xd[1], xma1[1]+xd[1]),
        yv=slice(xmi1[1]-xd[1], xma1[1]+xd[1]),
        zu_3d=slice(xmi1[2]-xd[2], xma1[2]+xd[2]),
        zw_3d=slice(xmi1[2]-xd[2], xma1[2]+xd[2]),
    ).compute()
    failed = [d for d in ('x', 'xu', 'y', 'yv', 'zu_3d', 'zw_3d') if ds_alue.sizes.get(d, 0) < 2]
    if failed:
        return _reuna_suunta(ds_palm, failed, ennuste.xk1)
    QD   = Q(ds_alue).drop_vars(['xu', 'yv', 'zw_3d'])
    Pnk, _ = label(xr.where(QD > Qa, 1, 0))
    Pn, Pl  = harvennus(Pnk, max(1, int(Q_koko)))
    ds_int  = _interpoloi_cc(ds_alue)
    ds_p2   = xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).rename('pyörre').expand_dims('time')
    return ds_alue, QD, Pn, Pl, ds_int, ds_p2


def _laske_etäisyydet(ds_int, ds_p2, Pl, xk1, dt):
    '''Step 2b: Forward-advects each candidate vortex and computes distance to xk1.

    Returns: list of (distance, label) pairs, unsorted.
    '''
    kandidaatit = []
    for i in range(1, Pl + 1):
        xk0, _, _, vk0 = sijainti_ja_nopeus(ds_int, ds_p2, i)
        xk2 = xk0 + 0.5 * vk0 * dt
        kandidaatit.append((float(np.linalg.norm(xk1 - xk2)), i))
    return kandidaatit


def _kand_ominaisuudet(lahimmat, ds_int, ds_alue, ds_p2, QD):
    '''Step 2c: Computes geometric/physical properties for the top-N candidate vortices.

    Returns: list of property dicts, one per candidate in lahimmat order.
    '''
    x_vals  = QD.coords['x'].values
    y_vals  = QD.coords['y'].values
    zu_vals = QD.coords['zu_3d'].values
    dx_k    = float(x_vals[1] - x_vals[0])  if len(x_vals)  > 1 else 1.0
    dy_k    = float(y_vals[1] - y_vals[0])  if len(y_vals)  > 1 else 1.0
    ds_stagn = xr.Dataset({v: ds_alue[v].reset_coords(drop=True) for v in ['u', 'v', 'w']})
    pn_sq    = ds_p2.squeeze().values
    u_cc, v_cc, w_cc = ds_int['u'].values, ds_int['v'].values, ds_int['w'].values
    kand_omn = []
    for _, ik in lahimmat:
        ctx = {
            'maski':    (pn_sq == ik).astype(bool),
            'dx': dx_k, 'dy': dy_k,
            'x': x_vals, 'y': y_vals, 'zu': zu_vals,
            'u_cc': u_cc, 'v_cc': v_cc, 'w_cc': w_cc,
            'ds_stagn': ds_stagn,
        }
        kand_omn.append(laske_pyörteen_ominaisuudet(ctx))
    return kand_omn


def _suhde(val, ref):
    '''Relative deviation |val - ref| / |ref|; NaN if ref is zero or NaN.'''
    if np.isfinite(ref) and ref != 0.0:
        return abs(val - ref) / abs(ref)
    return float('nan')


def _pisteytä_kandidaatit(lahimmat, kand_omn, ennuste, painot):
    '''Step 2d: Scores candidates and returns (best_index, all_scores).

    Score = weighted sum of normalised deviations:
        s_et   = distance / reference length
        s_vol  = |vol - vol_ref| / vol_ref
        s_ke   = |ke  - ke_ref|  / ke_ref
        s_vort = |vort - vort_ref| / vort_ref

    Only finite score components contribute to the total.
    Returns: (int index into lahimmat for the best candidate, list of all scores)
    '''
    w_et, w_vol, w_ke, w_vort = painot
    pisteet = []
    for (et, _), omn_k in zip(lahimmat, kand_omn):
        s_et = (
            et / ennuste.pituus
            if np.isfinite(ennuste.pituus) and ennuste.pituus != 0.0
            else float('nan')
        )
        s_vol  = _suhde(omn_k.get('tilavuus',            float('nan')), ennuste.tilavuus)
        s_ke   = _suhde(omn_k.get('kineettinen_energia', float('nan')), ennuste.ke)
        s_vort = _suhde(omn_k.get('pyörteysmagnituudi',  float('nan')), ennuste.vort)
        osat   = [w * t for w, t in
                  zip((w_et, w_vol, w_ke, w_vort), (s_et, s_vol, s_ke, s_vort))
                  if np.isfinite(t)]
        pisteet.append(sum(osat))
    return int(np.argmin(pisteet)), pisteet


# ---------------------------------------------------------------------------
# Main tracking function
# ---------------------------------------------------------------------------

def etsi_edellinen(
        ds_palm, ds_pyörre, i_pyörre, aika, debug=False, Qa=0.5,
        Q_koko=100, N_kandidaatit=10, kandidaatit_out=None,
        painot=(1.0, 1.0, 1.0, 1.0)):
    '''Tracks a vortex backward in time to find its identity in the previous timestep.

    Two-step prediction-and-matching algorithm:

    Step 1 – Prediction: back-advect current vortex by dt/2 → predicted position xk1.
    Step 2 – Matching: forward-advect each candidate from previous timestep by dt/2;
             score by distance + property similarity; select best match.

    Args:
        ds_palm:         xarray Dataset, PALM velocity data (staggered grid, all times)
        ds_pyörre:       xarray DataArray, labeled vortex field at current timestep
        i_pyörre:        int, label of the vortex to track
        aika:            int, time index of current timestep (previous = aika-1)
        debug:           bool, print detailed matching diagnostics
        Qa:              float, Q-criterion threshold for candidate identification
        Q_koko:          int, minimum vortex size (grid points)
        N_kandidaatit:   int, number of closest candidates to evaluate in detail
        kandidaatit_out: list, optional container to collect candidate properties
        painot:          tuple (w_et, w_vol, w_ke, w_vort), scoring weights

    Returns:
        xarray DataArray: labeled vortex field at previous timestep
        str:              edge-direction code if vortex left the domain (e.g. 'LY')
        None:             if no suitable candidate found
    '''
    # --- Step 1: prediction ---
    ennuste = _ennusta_taaksepäin(ds_palm, ds_pyörre, i_pyörre, aika)
    if isinstance(ennuste, str):
        return ennuste  # at domain boundary

    # --- Step 2a: find candidate vortices in search region ---
    tulos = _kandidaatit_alueelta(ds_palm, ennuste, aika, Qa, Q_koko)
    if isinstance(tulos, str):
        return tulos  # search region at domain boundary

    ds_alue, QD, Pn, Pl, ds_int, ds_p2 = tulos

    # --- Step 2b: rank candidates by advected distance ---
    kandidaatit = _laske_etäisyydet(ds_int, ds_p2, Pl, ennuste.xk1, ennuste.dt)
    if debug:
        for et, i in kandidaatit:
            print(f'Pyörre {i}: etäisyys odotettuun {et}')
    lahimmat = sorted(kandidaatit)[:N_kandidaatit]
    if not lahimmat:
        return None

    # --- Step 2c–d: score top-N candidates ---
    kand_omn = _kand_ominaisuudet(lahimmat, ds_int, ds_alue, ds_p2, QD)
    paras_k, pisteet = _pisteytä_kandidaatit(lahimmat, kand_omn, ennuste, painot)

    if debug and len(lahimmat) > 1:
        p0  = pisteet[paras_k]
        rel = [f'{p/p0:.2f}' for j, p in enumerate(pisteet) if j != paras_k]
        print(
            f'Pyörre {i_pyörre}: {len(lahimmat)-1} muun lähimmän kandidaatin '
            f'suhteelliset pisteet: {", ".join(rel)}'
        )

    if debug and kandidaatit_out is not None:
        aika_arvo = float(ds_palm.time.isel(time=aika-1).data)
        kand_step = []
        for omn_k, (_, _ik) in zip(kand_omn, lahimmat):
            omn_k['aika'] = aika_arvo
            kand_step.append(omn_k)
        kandidaatit_out.append(kand_step)

    # --- Relabel matched vortex with current vortex label ---
    _, i_pyörre2 = lahimmat[paras_k]
    if debug:
        print(f'Valittu pyörre {i_pyörre2}')
    Pn[Pn != i_pyörre2] = 0
    Pn[Pn == i_pyörre2] = i_pyörre
    return xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).rename('pyörre').expand_dims('time')

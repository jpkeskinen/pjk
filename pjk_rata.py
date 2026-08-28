#!/usr/bin/env python3
"""Trajectory-tracking workflow helpers for the pyörteet-radat CLI command.

This module contains the output-writing and tracking-loop logic that was
previously embedded directly in pjk.py.  Moving it here keeps pjk.py's
command functions within pylint's statement/branch/local-variable limits.

Public API (imported by pjk.py):
    rajaa_koordinaatit      – shrink spatial coordinates to smallest non-zero bbox
    kirjoita_kehykset       – merge per-timestep frame files into one NetCDF
    seuraa_alue_pyörteet    – area-mode backward tracking loop
    valitse_pyörre_globaali – pick a vortex by global size rank
    valitse_pyörre_alue     – pick a vortex by local size rank within a bbox
    seuraa_yksi_pyörre      – single-vortex backward tracking loop
"""

import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import xarray as xr

import pyörteet as pr


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _update_bounds(bounds, da, sp_dims):
    """Updates dimension bounds in-place based on non-zero values in da."""
    vals = da.squeeze().values
    mask = vals != 0
    if not mask.any():
        return
    for di, d in enumerate(sp_dims):
        other = tuple(k for k in range(len(sp_dims)) if k != di)
        proj  = mask.any(axis=other)
        idxs  = np.where(proj)[0]
        if idxs.size > 0:
            cv = da.coords[d].values
            bounds[d][0] = min(bounds[d][0], float(cv[idxs[0]]))
            bounds[d][1] = max(bounds[d][1], float(cv[idxs[-1]]))


def rajaa_koordinaatit(aika_tiedostot, sp_dims, sp_coords):
    """Computes the smallest bounding box covering all non-zero data in frame files.

    Returns a new sp_coords dict with coordinates trimmed to that bounding box.
    """
    bounds = {d: [np.inf, -np.inf] for d in sp_dims}
    for tiedostot in aika_tiedostot.values():
        for fn in tiedostot:
            with xr.open_dataarray(fn, decode_timedelta=False) as da:
                _update_bounds(bounds, da, sp_dims)
    uudet = {}
    for d in sp_dims:
        lo, hi = bounds[d]
        if np.isinf(lo):
            uudet[d] = sp_coords[d]
        else:
            maski = (sp_coords[d] >= lo) & (sp_coords[d] <= hi)
            uudet[d] = sp_coords[d][maski]
    return uudet


def _laske_koordinaatti_indeksit(da, sp_dims, coord_idx):
    """Computes output-file and source-file index arrays for sub-grid frame merging.

    Returns (out_idx, file_idx), both lists of numpy arrays, one per spatial dim.
    """
    out_idx, file_idx = [], []
    for d in sp_dims:
        oi, fi = [], []
        for k, v in enumerate(da.coords[d].values):
            key = float(v)
            if key in coord_idx[d]:
                oi.append(coord_idx[d][key])
                fi.append(k)
        out_idx.append(np.array(oi))
        file_idx.append(np.array(fi))
    return out_idx, file_idx


def _kirjoita_yksi_ajanhetki(data_var, time_var, i, t, tiedostot, spatial_shape, coord_idx, sp_dims):
    """Writes one timestep into an open NetCDF variable by combining frame files."""
    result = np.zeros(spatial_shape, dtype=data_var.dtype)
    for fn in tiedostot:
        with xr.open_dataarray(fn, decode_timedelta=False) as da:
            vals = da.values[0]
            if vals.shape == spatial_shape:
                np.maximum(result, vals, out=result)
            else:
                out_idx, file_idx = _laske_koordinaatti_indeksit(da, sp_dims, coord_idx)
                mesh      = np.ix_(*out_idx)
                file_mesh = np.ix_(*file_idx)
                result[mesh] = np.maximum(result[mesh], vals[file_mesh])
    time_var[i] = t
    data_var[i] = result


def kirjoita_kehykset(aika_tiedostot, output, spatial_dims, spatial_coords,
                      varnimi='__xarray_dataarray_variable__', attrs=None):
    """Merges per-timestep frame files into a single NetCDF output file.

    aika_tiedostot: dict {time_value: [filepath, ...]}
    spatial_dims:   list of spatial dimension names
    spatial_coords: dict {dim_name: coordinate array}
    """
    import netCDF4  # lazy: only needed here
    all_times    = sorted(aika_tiedostot.keys())
    spatial_shape = tuple(len(spatial_coords[d]) for d in spatial_dims)
    coord_idx = {d: {float(v): i for i, v in enumerate(spatial_coords[d])} for d in spatial_dims}
    first_file = aika_tiedostot[all_times[0]][0]
    with xr.open_dataarray(first_file, chunks={}, decode_timedelta=False) as sample:
        dtype = sample.dtype
    with netCDF4.Dataset(output, 'w', format='NETCDF4') as nc:
        nc.creation_time = datetime.now().isoformat()
        if attrs:
            for key, value in attrs.items():
                setattr(nc, key, value)
        nc.createDimension('time', len(all_times))
        time_var = nc.createVariable('time', 'f8', ('time',))
        time_var.axis = 'T'
        time_var.units = 'seconds'
        time_var.long_name = 'time'
        time_var.standard_name = 'time'
        for name in spatial_dims:
            nc.createDimension(name, len(spatial_coords[name]))
            nc.createVariable(name, 'f8', (name,))[:] = spatial_coords[name]
        data_var = nc.createVariable(
            varnimi, dtype, ('time',) + tuple(spatial_dims), fill_value=False)
        for i, t in enumerate(all_times):
            _kirjoita_yksi_ajanhetki(
                data_var, time_var, i, t,
                aika_tiedostot[t], spatial_shape, coord_idx, spatial_dims,
            )


# ---------------------------------------------------------------------------
# Vortex selection helpers
# ---------------------------------------------------------------------------

def valitse_pyörre_globaali(Pn, Pl, pyörre_sija):
    """Selects a vortex by its global size rank (1 = largest).

    Returns: (pi, pikoko) where pi is the label and pikoko is the grid-point count.
    Raises: ValueError if rank exceeds number of detected vortices.
    """
    if pyörre_sija > Pl:
        raise ValueError(
            f'--pyörre={pyörre_sija}, mutta löytyi vain {Pl} pyörrettä.'
        )
    pilkm = np.array([np.count_nonzero(Pn == i) for i in range(1, Pl + 1)], dtype=float)
    pi = int(np.argmax(pilkm == np.sort(pilkm)[-pyörre_sija]) + 1)
    return pi, int(pilkm[pi - 1])


def valitse_pyörre_alue(Pn, QD, alue, pyörre_sija):
    """Selects a vortex by local size rank within a spatial bounding box.

    Returns: (pi, pikoko).
    Raises: ValueError if no vortices found or rank exceeds count.
    """
    alue_pyörteet = pr.etsi_alueen_pyörteet(Pn, QD, alue)
    if not alue_pyörteet:
        raise ValueError('Hakualueelta ei löytynyt pyörteitä.')
    koot = sorted(
        [(p, int(np.count_nonzero(Pn == p))) for p in alue_pyörteet],
        key=lambda x: -x[1],
    )
    if pyörre_sija > len(koot):
        raise ValueError(
            f'--pyörre={pyörre_sija}, mutta hakualueelta löytyi vain {len(koot)} pyörrettä.'
        )
    return koot[pyörre_sija - 1]


# ---------------------------------------------------------------------------
# Area-mode tracking loop
# ---------------------------------------------------------------------------

def _seuraa_yhtä_alue_pyörrettä(ds, Pxr_init, rank_idx, n_total, Qa, Qk, debug, painot):
    """Tracks one vortex from area mode backward through time.

    Returns: (j_last, stop_syy, {aika_arvo: filename})
    """
    Pxr_uusi = Pxr_init
    j, jatkuu = 1, True
    stop_syy = 'täysi rata'
    tiedostot = {}
    etikeetti = f'  Seurataan pyörrettä {rank_idx}/{n_total}'
    print(f'{etikeetti}: ', end='', flush=True)
    while j < ds.time.size and jatkuu:
        tulos = pr.etsi_edellinen(
            ds, Pxr_uusi, rank_idx, -j,
            Q_koko=int(Qk / 5), Qa=Qa, debug=debug, painot=painot,
        )
        if tulos is None:
            stop_syy = 'kadonnut'
            jatkuu = False
        elif isinstance(tulos, str):
            stop_syy = f'reuna {tulos}'
            jatkuu = False
        else:
            Pxr_uusi = tulos
            print(f'\r{etikeetti}: aika-askel {j}/{ds.time.size - 1}', end='', flush=True)
            fn = f'_vortex_{rank_idx}_t{j}.nc'
            Pxr_uusi.to_netcdf(fn)
            tiedostot[float(Pxr_uusi.time.values[0])] = fn
            j += 1
    print(f'\r{etikeetti}: aika-askel {j - 1}/{ds.time.size - 1} ({stop_syy})')
    return j - 1, stop_syy, tiedostot


def seuraa_alue_pyörteet(ds, Pn, QD, alue_pyörteet, output, Qa, Qk, debug, optimoi, painot):
    """Tracks all vortices in the area list backward through time; writes combined NetCDF.

    Temporary frame files are created in the working directory and removed on completion.
    """
    temp_tiedostot = []
    aika_ryhmät = defaultdict(list)
    try:
        for rank_idx, pi in enumerate(alue_pyörteet, start=1):
            Pn_i = Pn.copy()
            Pn_i[Pn_i != pi] = 0
            Pn_i[Pn_i == pi] = rank_idx
            Pxr_init = xr.DataArray(Pn_i, coords=QD.coords, dims=QD.dims).expand_dims('time')
            fn0 = f'_vortex_{rank_idx}_t0.nc'
            Pxr_init.to_netcdf(fn0)
            temp_tiedostot.append(fn0)
            aika_ryhmät[float(Pxr_init.time.values[0])].append(fn0)
            _, _, uudet = _seuraa_yhtä_alue_pyörrettä(
                ds, Pxr_init.copy(), rank_idx, len(alue_pyörteet), Qa, Qk, debug, painot,
            )
            for aika_arvo, fn in uudet.items():
                temp_tiedostot.append(fn)
                aika_ryhmät[aika_arvo].append(fn)
        sp_dims   = list(QD.dims)
        sp_coords = {d: QD.coords[d].values for d in sp_dims}
        if optimoi:
            sp_coords = rajaa_koordinaatit(aika_ryhmät, sp_dims, sp_coords)
        kirjoita_kehykset(aika_ryhmät, output, sp_dims, sp_coords,
                          varnimi='pyörre', attrs={'Qa': Qa, 'Qk': Qk})
    finally:
        for nimi in temp_tiedostot:
            if os.path.exists(nimi):
                os.remove(nimi)


# ---------------------------------------------------------------------------
# Single-vortex mode helpers
# ---------------------------------------------------------------------------

def _laske_omn_asteleella(ds, Pxr, pi, dx, dy):
    """Computes vortex geometric/physical properties at one tracking timestep.

    Selects the velocity field from ds for the timestep stored in Pxr,
    subsets to the Pxr spatial extent, and calls laske_pyörteen_ominaisuudet.

    Returns: property dict (see pyörteet_ominaisuudet.laske_pyörteen_ominaisuudet)
    """
    x_vals  = Pxr.coords['x'].values
    y_vals  = Pxr.coords['y'].values
    zu_vals = Pxr.coords['zu_3d'].values
    ds_sub  = ds.sel(
        time=float(Pxr.time.values[0]), method='nearest',
    ).sel(
        x=slice(x_vals[0], x_vals[-1]),
        xu=slice(x_vals[0], x_vals[-1]),
        y=slice(y_vals[0], y_vals[-1]),
        yv=slice(y_vals[0], y_vals[-1]),
        zu_3d=slice(zu_vals[0], zu_vals[-1]),
        zw_3d=slice(zu_vals[0], zu_vals[-1]),
    ).compute()
    ds_stagn = xr.Dataset({v: ds_sub[v].reset_coords(drop=True) for v in ['u', 'v', 'w']})
    ds_vel   = ds_stagn.interp(
        xu=xr.DataArray(ds_sub.x.values,        dims='x'),
        yv=xr.DataArray(ds_sub.y.values,        dims='y'),
        zw_3d=xr.DataArray(ds_sub.zu_3d.values, dims='zu_3d'),
    )
    konteksti = {
        'maski':    (Pxr.squeeze().values == pi).astype(bool),
        'dx': dx, 'dy': dy,
        'x': x_vals, 'y': y_vals, 'zu': zu_vals,
        'u_cc': ds_vel['u'].values,
        'v_cc': ds_vel['v'].values,
        'w_cc': ds_vel['w'].values,
        'ds_stagn': ds_stagn,
    }
    return pr.laske_pyörteen_ominaisuudet(konteksti)


def _seuraa_rata_silmukka(ds, Pxr_init, pi, Qa, Qk, debug, ominaisuudet, painot, dx, dy):
    """Runs the backward tracking while-loop for a single vortex.

    Returns: (j_last, stop_syy, frame_files, aika_tiedostot, ominaisuus_lista, kand_lista)
    """
    Pxr_uusi   = Pxr_init
    j, jatkuu  = 1, True
    stop_syy   = 'täysi rata'
    frame_files     = []
    aika_tiedostot  = {}
    ominaisuus_lista = [] if ominaisuudet else None
    kand_lista       = [] if (ominaisuudet and debug) else None
    print('  Seurataan rataa: ', end='', flush=True)
    while j < ds.time.size and jatkuu:
        tulos = pr.etsi_edellinen(
            ds, Pxr_uusi, pi, -j, Q_koko=int(Qk / 5), Qa=Qa, debug=debug,
            kandidaatit_out=kand_lista, painot=painot,
        )
        if tulos is None:
            stop_syy = 'kadonnut'
            jatkuu = False
        elif isinstance(tulos, str):
            stop_syy = f'reuna {tulos}'
            jatkuu = False
        else:
            Pxr_uusi = tulos
            print(f'\r  Seurataan rataa: aika-askel {j}/{ds.time.size - 1}', end='', flush=True)
            fn = f'_frame_t{j}.nc'
            Pxr_uusi.to_netcdf(fn)
            frame_files.append(fn)
            aika_tiedostot[float(Pxr_uusi.time.values[0])] = [fn]
            if ominaisuudet:
                omn = _laske_omn_asteleella(ds, Pxr_uusi, pi, dx, dy)
                omn['aika'] = float(Pxr_uusi.time.values[0])
                ominaisuus_lista.append(omn)
            j += 1
    print(f'\r  Seurataan rataa: aika-askel {j - 1}/{ds.time.size - 1} ({stop_syy})')
    return j - 1, stop_syy, frame_files, aika_tiedostot, ominaisuus_lista, kand_lista


def seuraa_yksi_pyörre(ds, Pn, QD, pi, output, Qa, Qk, debug, ominaisuudet, optimoi, painot):
    """Tracks a single vortex backward through all timesteps; writes NetCDF.

    Optionally computes and plots geometric/physical properties (ominaisuudet=True).
    Temporary frame files are created in the working directory and removed on completion.
    """
    dx = float(QD.coords['x'].values[1]   - QD.coords['x'].values[0])
    dy = float(QD.coords['y'].values[1]   - QD.coords['y'].values[0])
    Pn[Pn != pi] = 0
    Pxr = xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).rename('pyörre').expand_dims('time')
    frame_files = ['_frame_t0.nc']
    Pxr.to_netcdf(frame_files[0])
    aika_tiedostot = {float(Pxr.time.values[0]): [frame_files[0]]}
    ominaisuus_lista = None
    kand_lista       = None
    if ominaisuudet:
        omn0 = _laske_omn_asteleella(ds, Pxr, pi, dx, dy)
        omn0['aika'] = float(Pxr.time.values[0])
        ominaisuus_lista = [omn0]
        kand_lista = [] if debug else None
    try:
        _, _, mehr_files, mehr_aika, mehr_omn, mehr_kand = _seuraa_rata_silmukka(
            ds, Pxr.copy(), pi, Qa, Qk, debug, ominaisuudet, painot, dx, dy,
        )
        frame_files.extend(mehr_files)
        aika_tiedostot.update(mehr_aika)
        if ominaisuudet and mehr_omn:
            ominaisuus_lista.extend(mehr_omn)
        if kand_lista is not None and mehr_kand:
            kand_lista.extend(mehr_kand)
        sp_dims   = list(QD.dims)
        sp_coords = {d: QD.coords[d].values for d in sp_dims}
        if optimoi:
            sp_coords = rajaa_koordinaatit(aika_tiedostot, sp_dims, sp_coords)
        kirjoita_kehykset(aika_tiedostot, output, sp_dims, sp_coords,
                          varnimi='pyörre', attrs={'Qa': Qa, 'Qk': Qk})
        if ominaisuudet and ominaisuus_lista:
            ominaisuus_lista.sort(key=lambda d: d['aika'])
            pr.laske_johdetut_ominaisuudet(ominaisuus_lista)
            omn_pohja = output.replace('.nc', '') + '_ominaisuudet'
            pr.piirra_ominaisuudet(ominaisuus_lista, omn_pohja, kand_lista)
    finally:
        for fn in frame_files:
            if os.path.exists(fn):
                os.remove(fn)

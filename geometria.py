#!/usr/bin/env python3

# Staattinen geometria: topografiamaskki ja LAD-maskki.

# Jukka-Pekka Keskinen
# 2025–2026

"""Create terrain and leaf-area-density masks for PALM datasets."""

from datetime import datetime

import numpy as np
import xarray as xr


def topo3d(dspids, dsdata, tinimi=None):
    '''Luo topografiamaskin netCDF-muodossa PIDS_STATIC-tiedoston ja
    annetun 3D-DATA-tiedoston pohjalta.

    Args:
        dpidss: xarray Dataset, joka sisältää PIDS_STATIC-tiedoston datan.
        dsdata: xarray Dataset, joka sisältää 3D-DATA-tiedoston datan.
        tinimi: Topografiatiedoston nimi. Tallennetaan, jos määritetty.

    Returns:
        topo: xarray DataArray, joka sisältää topografiamaskin.

    '''

    # Interpoloidaan vaaktaso
    th = (dspids['zt'] - dspids['zt'].min()).interp(
        x=dsdata.x,y=dsdata.y,method='nearest',kwargs={'fill_value':'extrapolate'})

    # Lasketaan tarvittavan pystyakselin korkeus
    tz = dsdata.zu_3d[dsdata.zu_3d<(dspids['zt'].max()-dspids['zt'].min())]

    topo = (th < tz).astype('float32').transpose('zu_3d', 'y', 'x').rename('topo')

    if tinimi is not None:
        ds = topo.to_dataset()
        ds.attrs['creation_time'] = datetime.now().isoformat()
        ds.to_netcdf(tinimi)

    return topo


def lad3d(dspids, dsdata, ladnimi=None):
    '''Luo LAD-maskin netCDF-muodossa PIDS_STATIC-tiedoston ja
    annetun 3D-DATA-tiedoston pohjalta.

    Args:
        dpidss: xarray Dataset, joka sisältää PIDS_STATIC-tiedoston datan.
        dsdata: xarray Dataset, joka sisältää 3D-DATA-tiedoston datan.
        ladnimi: LAD-tiedoston nimi. Tallennetaan, jos määritetty.

    Returns:
        lad: xarray DataArray, joka sisältää LAD-maskin.

    Algoritmi: LAD on alun perin maanpinnalta laskettuna (zlad-akseli).
    Siirto tehdään laskemalla kullekin (x,y)-pisteelle lähin z-indeksi
    maastonkorkeuteen ja siirtämällä lähde-indeksiä alaspäin vastaavasti.
    Näin LAD seuraa maastonkorkeuden vaihtelua.
    '''

    # Lasketaan maastonkorkeus suhteessa alimpaan kohtaan.
    mk = dspids['zt'] - dspids['zt'].min()

    # Luodaan korkeampi pystyakseli
    tz = dsdata.zu_3d[ dsdata.zu_3d
                       < (mk.max()+dspids['zlad'].max())]

    # Interpoloidaan uuteen koordinaatistoon
    lad = dspids['lad'].interp(
        x=dsdata.x,y=dsdata.y,zlad=tz,method='nearest',kwargs={'fill_value':0.0}
    ).drop_vars('zlad')

    lad_np = lad.values                        # (nz, ny, nx)
    zu_np  = lad.zu_3d.values                  # (nz,)
    mk_np  = mk.interp(x=lad.x, y=lad.y,
                       method='nearest',
                       kwargs={'fill_value': 'extrapolate'}).values  # (nx, ny)

    # Shift amounts: for each (x, y) find the z-index closest to terrain height
    shifts = np.abs(zu_np[np.newaxis, np.newaxis, :] -
                    mk_np[:, :, np.newaxis]).argmin(axis=2)  # (nx, ny)

    nz, ny, nx = lad_np.shape

    # Build source index array: src_k[k, j, i] = k - shifts[i, j]
    k_idx    = np.arange(nz)[:, np.newaxis, np.newaxis]   # (nz,  1,  1)
    shifts_T = shifts.T[np.newaxis, :, :]                  # ( 1, ny, nx)
    src_k    = k_idx - shifts_T                            # (nz, ny, nx)

    valid      = src_k >= 0
    src_k_clip = np.clip(src_k, 0, nz - 1)

    # Gather and zero-fill using advanced indexing
    ny_idx = np.arange(ny)[np.newaxis, :, np.newaxis]     # ( 1, ny,  1)
    nx_idx = np.arange(nx)[np.newaxis, np.newaxis, :]     # ( 1,  1, nx)
    lad_np = np.where(valid, lad_np[src_k_clip, ny_idx, nx_idx], 0.0)

    lad = xr.DataArray(lad_np, coords=lad.coords, dims=lad.dims).rename('lad')

    if ladnimi is not None:
        ds = lad.to_dataset()
        ds.attrs['creation_time'] = datetime.now().isoformat()
        ds.to_netcdf(ladnimi)

    return lad

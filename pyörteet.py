#!/usr/bin/env python3

# Pyörteiden tunnistus ja rata-analyysi Q-kriteerin avulla.

# Jukka-Pekka Keskinen
# 2026

import sys
import xarray as xr
import numpy as np
from scipy.ndimage import label
from kentta import Q
from tqdm import tqdm
from dask.diagnostics import ProgressBar

# Pakolliset muuttujat ja koordinaatit Q-kriteerin laskentaan
PAKOLLISET_MUUTTUJAT = ['u', 'v', 'w']
PAKOLLISET_KOORDINAATIT = ['x', 'y', 'zu_3d', 'xu', 'yv', 'zw_3d', 'time']

def tarkista_syötetiedosto(ds):
    '''Tarkistaa, että syötetiedosto sisältää tarvittavat muuttujat ja koordinaatit.

    Args:
        ds: xarray Dataset, joka sisältää tarkistettavan datan.

    Raises:
        SystemExit: Jos pakolliset muuttujat tai koordinaatit puuttuvat.
    '''
    puuttuvat_muuttujat = [m for m in PAKOLLISET_MUUTTUJAT if m not in ds]
    puuttuvat_koordinaatit = [k for k in PAKOLLISET_KOORDINAATIT if k not in ds.coords]

    virheet = []
    if puuttuvat_muuttujat:
        virheet.append(f'Puuttuvat muuttujat: {", ".join(puuttuvat_muuttujat)}')
    if puuttuvat_koordinaatit:
        virheet.append(f'Puuttuvat koordinaatit: {", ".join(puuttuvat_koordinaatit)}')

    if virheet:
        print('Virhe: Syötetiedosto ei sisällä kaikkia tarvittavia kenttiä.')
        for v in virheet:
            print(f'  {v}')
        print(f'Pakolliset muuttujat: {", ".join(PAKOLLISET_MUUTTUJAT)}')
        print(f'Pakolliset koordinaatit: {", ".join(PAKOLLISET_KOORDINAATIT)}')
        sys.exit(1)

    if ds.time.size < 2:
        print('Virhe: Syötetiedostossa täytyy olla vähintään kaksi aika-askelta.')
        sys.exit(1)

def harvennus(la, harvennus_koko):
    '''Harventaa merkittyjä pyörteitä. Harvennus_koko määrittää, kuinka
    monta pistettä pyörteen pitää sisältää, jotta se säilyy.

    Algoritmi: np.bincount laskee jokaisen tunnisteen esiintymismäärän
    tasaisessa taulukossa ilman silmukkaa. Vertaamalla harvennus_kokoon
    saadaan boolean-maski, jolla voidaan suoraan indeksoida la-taulukon
    arvot ja ajaa label uudelleen vain hyväksytyille alueille.
    '''

    kk = np.bincount(la.ravel())>harvennus_koko
    kk[0] = False # Taustaa ei lasketa
    la1, nf1 = label(kk[la])

    return la1, nf1

def sijainti_ja_nopeus(xrds, xrpi, pin):
    '''Laskee pyörteen sijainnin ja nopeuden.

    Args:
        xrds: xarray Dataset, joka sisältää Palm-tiedot interpoloituna koppien keskipisteisiin.
        xrpi: xarray DataArray, joka sisältää indeksoidut pyörteet.
        pin: int, pyörteen indeksi.
    Returns:
        uxk: np.array, pyörteen keskimääräinne sijainti (x,y,z).
        uvk: np.array, pyörteen keskimääräinen nopeus (u,v,w).
        uxma: np.array, pyörteen maksimi sijainti (x,y,z).
        uxmi: np.array, pyörteen minimi sijainti (x,y,z).
    '''

    u_da = xrds['u']
    dims  = u_da.dims
    shape = u_da.shape

    mask = xrpi.squeeze().values == pin  # (zu_3d, y, x) bool

    def _bc(arr, dim_name):
        ax = dims.index(dim_name)
        s = [1] * len(dims)
        s[ax] = len(arr)
        return np.broadcast_to(arr.reshape(s), shape)

    x_sel  = _bc(xrds['x'].values,    'x')[mask]
    y_sel  = _bc(xrds['y'].values,    'y')[mask]
    zu_sel = _bc(xrds['zu_3d'].values, 'zu_3d')[mask]
    u_sel  = u_da.values[mask]
    v_sel  = xrds['v'].values[mask]
    w_sel  = xrds['w'].values[mask]

    uxk  = np.array([np.nanmean(x_sel),  np.nanmean(y_sel),  np.nanmean(zu_sel)])
    uxma = np.array([np.nanmax(x_sel),   np.nanmax(y_sel),   np.nanmax(zu_sel)])
    uxmi = np.array([np.nanmin(x_sel),   np.nanmin(y_sel),   np.nanmin(zu_sel)])
    uvk  = np.array([np.nanmean(u_sel),  np.nanmean(v_sel),  np.nanmean(w_sel)])

    return uxk, uxma, uxmi, uvk


def laske_pyörremäärät(QQ, askel=0.1, kynnykset=None):
    '''Laskee pyörteiden lukumäärän eri Q-kynnysarvoilla.

    Args:
        QQ: xarray DataArray, Q-kriteerikentttä.
        askel: float, kynnysarvon askel (käytetään jos kynnykset on None).
        kynnykset: numpy array, valmiit kynnysarvot (valinnainen).

    Returns:
        kynnykset: numpy array, Q-kynnysarvot.
        lkm: numpy array, pyörteiden lukumäärät kullakin kynnysarvolla.
    '''
    if kynnykset is None:
        q_max = float(QQ.max())
        kynnykset = np.arange(0, q_max, askel)
    lkm = np.zeros(len(kynnykset), dtype=int)
    QQ_np = QQ.values
    for i, qa in enumerate(kynnykset):
        _, n = label(QQ_np > qa)
        lkm[i] = n
    return kynnykset, lkm


def laske_pyörrenopeudet(ds, QD, Qa=0.5, Qk=1):
    """Laskee pyörteiden keski-nopeudet (vaaka ja pysty).

    Palauttaa tuple (uh, uv) numpy-taulukkoina, joissa kukin alkio
    on yhden pyörteen hilapisteiden keskiarvo.
    """
    la, nf = label(xr.where(QD > Qa, 1, 0))
    if nf == 0:
        return np.array([]), np.array([])

    dsuh = np.sqrt(ds['u'].interp(xu=ds.x)**2 + ds['v'].interp(yv=ds.y)**2)
    dsuv = ds['w'].interp(zw_3d=ds.zu_3d)

    labels = la.ravel()
    mask = labels > 0
    labels_m = labels[mask]

    uh_field = dsuh.data.ravel()
    uv_field = dsuv.data.ravel()
    uh_m = uh_field[mask]
    uv_m = uv_field[mask]

    counts = np.bincount(labels_m)
    uh_sum = np.bincount(labels_m, weights=uh_m)
    uv_sum = np.bincount(labels_m, weights=uv_m)

    uh = uh_sum[1:nf+1] / counts[1:nf+1]
    uv = uv_sum[1:nf+1] / counts[1:nf+1]

    if Qk > 1:
        valid = counts[1:nf+1] >= Qk
        uh = uh[valid]
        uv = uv[valid]

    return uh, uv


def etsi_alueen_pyörteet(Pn, QD, alue):
    '''Etsii hakualueen sisällä olevat pyörteet.

    Args:
        Pn: numpy array, merkitty pyörrekenttä.
        QD: xarray DataArray, Q-kriteerikenttä (sisältää koordinaatit).
        alue: tuple (xmin, xmax, ymin, ymax, zmin, zmax).

    Returns:
        list: Pyörretunnisteet, jotka ovat hakualueella.
    '''
    xmin, xmax, ymin, ymax, zmin, zmax = alue

    Pn_xr = xr.DataArray(Pn, coords=QD.coords, dims=QD.dims)
    Pn_alue = Pn_xr.sel(
        x=slice(xmin, xmax),
        y=slice(ymin, ymax),
        zu_3d=slice(zmin, zmax)
    ).values

    labels = np.unique(Pn_alue)
    return [int(i) for i in labels if i > 0]


def etsi_edellinen(ds_palm, ds_pyörre, i_pyörre, aika, debug=False, Qa=0.5, Q_koko=100):
    '''Etsii edeltävästä aika-askeleesta vastaavaan pyörteen.

    Algoritmi (kaksiaskelinen ennuste ja sovitus):
      1. Advektoi nykyinen pyörre taaksepäin puoli dt:tä ennustamaan uusi
         keskipiste (xk1). Tämä antaa odotetun sijainnin edellisessä
         aika-askeleessa.
      2. Käy läpi kaikki edellisen aika-askeleen Q-pyörteet ja advektoi
         jokainen eteen päin puoli dt:tä (xk2). Valitaan pyörre, jonka
         xk2 on lähinnä xk1:tä.

    Args:
        ds_palm: xarray Dataset, alkuperäinen Palm-tiedosto (häkkilevyt).
        ds_pyörre: xarray DataArray, joka sisältää indeksoidut pyörteet.
        i_pyörre: int, pyörteen indeksi, jota seurataan.
        aika: int, aika-askeleen indeksi, josta etsitään edeltävää pyörrettä.
    '''

    # Aika-askel
    dt = ds_palm.time.isel(time=aika).data - ds_palm.time.isel(time=(aika-1)).data

    # Lasketaan puolivälisijainti taaksepäin
    mask  = ds_pyörre.squeeze() == i_pyörre
    x_min = float(ds_pyörre.x.where(mask.any(('y', 'zu_3d'))).min(skipna=True))
    x_max = float(ds_pyörre.x.where(mask.any(('y', 'zu_3d'))).max(skipna=True))
    y_min = float(ds_pyörre.y.where(mask.any(('x', 'zu_3d'))).min(skipna=True))
    y_max = float(ds_pyörre.y.where(mask.any(('x', 'zu_3d'))).max(skipna=True))
    z_min = float(ds_pyörre.zu_3d.where(mask.any(('x', 'y'))).min(skipna=True))
    z_max = float(ds_pyörre.zu_3d.where(mask.any(('x', 'y'))).max(skipna=True))
    ds_sub_stag = ds_palm.isel(time=aika).sel(
        x=slice(x_min, x_max), xu=slice(x_min, x_max),
        y=slice(y_min, y_max), yv=slice(y_min, y_max),
        zu_3d=slice(z_min, z_max), zw_3d=slice(z_min, z_max)
    ).compute()
    for dim in ('x', 'xu', 'y', 'yv', 'zu_3d', 'zw_3d'):
        if ds_sub_stag.sizes.get(dim, 0) < 2:
            print('Pyörre on saavuttanut toimialueen reunan, seuranta pysähtyy.')
            return None
    dsi_sub = xr.Dataset({v: ds_sub_stag[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}).interp(
        xu=xr.DataArray(ds_sub_stag.x.values, dims='x'),
        yv=xr.DataArray(ds_sub_stag.y.values, dims='y'),
        zw_3d=xr.DataArray(ds_sub_stag.zu_3d.values, dims='zu_3d')
    )
    ds_pyörre_sub = ds_pyörre.squeeze().sel(
        x=slice(x_min, x_max), y=slice(y_min, y_max), zu_3d=slice(z_min, z_max)
    )
    xk0, xma0, xmi0, vk0 = sijainti_ja_nopeus(dsi_sub, ds_pyörre_sub, i_pyörre)
    xk1 = xk0 - 0.5*vk0*dt
    xma1 = xma0 - 0.5*vk0*dt
    xmi1 = xmi0 - 0.5*vk0*dt

    xd = xma1 - xmi1

    del xk0
    del xma0
    del xmi0
    del vk0

    # Katsotaan minne edeltävän aika-askeleen pyörteet päätyvät
    with ProgressBar(dt=1.0):
        ds_alue = ds_palm.isel(time=(aika-1)).sel(
            x=slice(xmi1[0]-xd[0],xma1[0]+xd[0]),xu=slice(xmi1[0]-xd[0],xma1[0]+xd[0]),
            y=slice(xmi1[1]-xd[1],xma1[1]+xd[1]),yv=slice(xmi1[1]-xd[1],xma1[1]+xd[1]),
            zu_3d=slice(xmi1[2]-xd[2],xma1[2]+xd[2]),zw_3d=slice(xmi1[2]-xd[2],xma1[2]+xd[2])
        ).compute()
    for dim in ('x', 'xu', 'y', 'yv', 'zu_3d', 'zw_3d'):
        if ds_alue.sizes.get(dim, 0) < 2:
            print('Pyörre on saavuttanut toimialueen reunan, seuranta pysähtyy.')
            return None
    QD = Q(ds_alue).drop_vars(['xu','yv','zw_3d'])
    Pnk, _ = label(xr.where(QD>Qa,1,0))
    Pn, Pl = harvennus(Pnk, max(1,int(Q_koko)))
    ds_pyörre2 = xr.DataArray(Pn,coords=QD.coords,dims=QD.dims).expand_dims('time')
    if debug:
        ds_pyörre2.to_netcdf('P2.nc')
    etmin = 10.0
    i_pyörre2 = np.nan
    ds_interpoloitup = xr.Dataset({v: ds_alue[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}).interp(
        xu=xr.DataArray(ds_alue.x.values, dims='x'),
        yv=xr.DataArray(ds_alue.y.values, dims='y'),
        zw_3d=xr.DataArray(ds_alue.zu_3d.values, dims='zu_3d')
    )
    for i in tqdm(range(1,Pl+1), desc=f'Aika-askel {aika-1}', delay=5):
        xk0, xma0, xmi0, vk0 = sijainti_ja_nopeus(ds_interpoloitup, ds_pyörre2, i)
        # Puolivälisijainti eteen päin
        xk2 = xk0 + 0.5*vk0*dt
        et = np.linalg.norm(xk1-xk2)
        if debug:
            print(f'Pyörre {i}: sijainti {xk2}, etäisyys odotettuun {et}')
        if et < etmin:
            etmin = et
            i_pyörre2 = i

    if not np.isnan(i_pyörre2):
        Pn[Pn!=i_pyörre2] = 0
        Pn[Pn==i_pyörre2] = i_pyörre
        ds_pyörre3 = xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).expand_dims('time')
        if debug:
            ds_pyörre3.to_netcdf('P3.nc')
            print(f'Valittu pyörre {i_pyörre2}')

        return ds_pyörre3

    else:
        print('Ei löytynyt pyörrettä, joka olisi ollut lähellä odotettua sijaintia.')
        return None

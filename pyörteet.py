#!/usr/bin/env python3

# Pyörteiden tunnistus ja rata-analyysi Q-kriteerin avulla.

# Jukka-Pekka Keskinen
# 2026

import sys
import xarray as xr
import numpy as np
from scipy.ndimage import label
from kentta import Q, vorticity
from typing import NamedTuple, Callable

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


def _reuna_suunta(ds_palm, failed_dims, pos):
    '''Palauttaa suuntakirjaimet (P/E/I/L/Y/A) epäonnistuneille ulottuvuuksille.'''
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


def etsi_edellinen(ds_palm, ds_pyörre, i_pyörre, aika, debug=False, Qa=0.5, Q_koko=100, N_kandidaatit=10, kandidaatit_out=None, painot=(1.0, 1.0, 1.0, 1.0)):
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
    failed = [d for d in ('x', 'xu', 'y', 'yv', 'zu_3d', 'zw_3d') if ds_sub_stag.sizes.get(d, 0) < 2]
    if failed:
        pos = np.array([(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2])
        return _reuna_suunta(ds_palm, failed, pos)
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

    # Referenssipyörteen ominaisuudet pisteytykseen
    _x_ref  = ds_sub_stag.coords['x'].values
    _y_ref  = ds_sub_stag.coords['y'].values
    _zu_ref = ds_sub_stag.coords['zu_3d'].values
    _konteksti_ref = {
        'maski':    (ds_pyörre_sub.values == i_pyörre).astype(bool),
        'dx':       float(_x_ref[1] - _x_ref[0]) if len(_x_ref) > 1 else 1.0,
        'dy':       float(_y_ref[1] - _y_ref[0]) if len(_y_ref) > 1 else 1.0,
        'x': _x_ref, 'y': _y_ref, 'zu': _zu_ref,
        'u_cc':     dsi_sub['u'].values,
        'v_cc':     dsi_sub['v'].values,
        'w_cc':     dsi_sub['w'].values,
        'ds_stagn': xr.Dataset({v: ds_sub_stag[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}),
    }
    _omn_ref     = laske_pyörteen_ominaisuudet(_konteksti_ref)
    tilavuus_ref = _omn_ref.get('tilavuus',            float('nan'))
    pituus_ref   = _omn_ref.get('pituus',              float('nan'))
    ke_ref       = _omn_ref.get('kineettinen_energia',  float('nan'))
    vort_ref     = _omn_ref.get('pyörteysmagnituudi',   float('nan'))
    del _x_ref, _y_ref, _zu_ref, _konteksti_ref, _omn_ref

    xd = xma1 - xmi1

    del xk0
    del xma0
    del xmi0
    del vk0

    # Katsotaan minne edeltävän aika-askeleen pyörteet päätyvät
    ds_alue = ds_palm.isel(time=(aika-1)).sel(
        x=slice(xmi1[0]-xd[0],xma1[0]+xd[0]),xu=slice(xmi1[0]-xd[0],xma1[0]+xd[0]),
        y=slice(xmi1[1]-xd[1],xma1[1]+xd[1]),yv=slice(xmi1[1]-xd[1],xma1[1]+xd[1]),
        zu_3d=slice(xmi1[2]-xd[2],xma1[2]+xd[2]),zw_3d=slice(xmi1[2]-xd[2],xma1[2]+xd[2])
    ).compute()
    failed = [d for d in ('x', 'xu', 'y', 'yv', 'zu_3d', 'zw_3d') if ds_alue.sizes.get(d, 0) < 2]
    if failed:
        return _reuna_suunta(ds_palm, failed, xk1)
    QD = Q(ds_alue).drop_vars(['xu','yv','zw_3d'])
    Pnk, _ = label(xr.where(QD>Qa,1,0))
    Pn, Pl = harvennus(Pnk, max(1,int(Q_koko)))
    ds_pyörre2 = xr.DataArray(Pn,coords=QD.coords,dims=QD.dims).rename('pyörre').expand_dims('time')
    ds_interpoloitup = xr.Dataset({v: ds_alue[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}).interp(
        xu=xr.DataArray(ds_alue.x.values, dims='x'),
        yv=xr.DataArray(ds_alue.y.values, dims='y'),
        zw_3d=xr.DataArray(ds_alue.zu_3d.values, dims='zu_3d')
    )
    x_vals    = QD.coords['x'].values
    y_vals    = QD.coords['y'].values
    zu_vals   = QD.coords['zu_3d'].values
    dx_k      = float(x_vals[1] - x_vals[0])  if len(x_vals)  > 1 else 1.0
    dy_k      = float(y_vals[1] - y_vals[0])  if len(y_vals)  > 1 else 1.0
    ds_stagn_k = xr.Dataset({v: ds_alue[v].reset_coords(drop=True) for v in ['u', 'v', 'w']})
    u_cc      = ds_interpoloitup['u'].values
    v_cc      = ds_interpoloitup['v'].values
    w_cc      = ds_interpoloitup['w'].values
    pn_sq     = ds_pyörre2.squeeze().values
    kandidaatit = []
    for i in range(1, Pl + 1):
        xk0, xma0, xmi0, vk0 = sijainti_ja_nopeus(ds_interpoloitup, ds_pyörre2, i)
        # Puolivälisijainti eteen päin
        xk2 = xk0 + 0.5*vk0*dt
        et = np.linalg.norm(xk1-xk2)
        if debug:
            print(f'Pyörre {i}: sijainti {xk2}, etäisyys odotettuun {et}')
        kandidaatit.append((et, i))

    kandidaatit.sort(key=lambda x: x[0])
    lahimmat = kandidaatit[:N_kandidaatit]

    if lahimmat:
        # Lasketaan kandidaattien ominaisuudet
        kand_omn = []
        for _, ik in lahimmat:
            konteksti_k = {
                'maski':    (pn_sq == ik).astype(bool),
                'dx': dx_k, 'dy': dy_k,
                'x': x_vals, 'y': y_vals, 'zu': zu_vals,
                'u_cc': u_cc, 'v_cc': v_cc, 'w_cc': w_cc,
                'ds_stagn': ds_stagn_k,
            }
            kand_omn.append(laske_pyörteen_ominaisuudet(konteksti_k))

        def _suhde(val, ref):
            '''Suhteellinen poikkeama |val - ref| / |ref|; NaN jos ref on 0 tai NaN.'''
            if np.isfinite(ref) and ref != 0.0:
                return abs(val - ref) / abs(ref)
            return float('nan')

        # Pisteytys: normaalistettu etäisyys + suhteelliset poikkeamat ominaisuuksissa
        w_et, w_vol, w_ke, w_vort = painot
        pisteet = []
        for (et, ik), omn_k in zip(lahimmat, kand_omn):
            s_et   = (et / pituus_ref) if (np.isfinite(pituus_ref) and pituus_ref != 0.0) else float('nan')
            s_vol  = _suhde(omn_k.get('tilavuus',            float('nan')), tilavuus_ref)
            s_ke   = _suhde(omn_k.get('kineettinen_energia', float('nan')), ke_ref)
            s_vort = _suhde(omn_k.get('pyörteysmagnituudi',  float('nan')), vort_ref)
            osat   = [w * t for w, t in zip((w_et, w_vol, w_ke, w_vort), (s_et, s_vol, s_ke, s_vort)) if np.isfinite(t)]
            pisteet.append(sum(osat))
            if debug:
                print(
                    f'Pyörre {ik}: pisteet {sum(osat):.3f} '
                    f'(et={s_et:.3f}, vol={s_vol:.3f}, ke={s_ke:.3f}, vort={s_vort:.3f})'
                )

        paras_k  = int(np.argmin(pisteet))
        _, i_pyörre2 = lahimmat[paras_k]

        if debug and len(lahimmat) > 1:
            paras_pisteet = pisteet[paras_k]
            suhteelliset  = [f'{p/paras_pisteet:.2f}' for j, p in enumerate(pisteet) if j != paras_k]
            print(f'Pyörre {i_pyörre}: {len(lahimmat)-1} muun lähimmän kandidaatin suhteelliset pisteet: {", ".join(suhteelliset)}')

        if debug and kandidaatit_out is not None:
            aika_arvo = float(ds_palm.time.isel(time=aika-1).data)
            kand_step = []
            for omn_k, (_, ik) in zip(kand_omn, lahimmat):
                omn_k['aika'] = aika_arvo
                kand_step.append(omn_k)
            kandidaatit_out.append(kand_step)

        Pn[Pn!=i_pyörre2] = 0
        Pn[Pn==i_pyörre2] = i_pyörre
        ds_pyörre3 = xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).rename('pyörre').expand_dims('time')
        if debug:
            print(f'Valittu pyörre {i_pyörre2}')

        return ds_pyörre3

    else:
        return None


# ---------------------------------------------------------------------------
# Ominaisuusrekisteri
# ---------------------------------------------------------------------------

class Ominaisuus(NamedTuple):
    avain:         str              # result dict key, e.g. 'tilavuus'
    funktio:       Callable         # (konteksti: dict) -> float; None for post-hoc quantities
    teema:         str              # theme for output file grouping, e.g. 'geometria'
    otsikko:       str              # plot title and y-axis label
    yksikkö:       str              # y-axis unit
    subplot_avain: str  = None      # if set, quantities with the same key share one subplot
    label:         str  = None      # legend label when multiple lines share a subplot
    linestyle:     str  = '-'       # matplotlib linestyle, e.g. '--' for predicted
    vari:          str  = None      # matplotlib color; None = auto-cycle per subplot


# ---------------------------------------------------------------------------
# Per-quantity functions
#
# Each function takes a single context dict (konteksti) and returns a float
# (or nan if the quantity cannot be computed). The docstring lists which
# context keys the function reads.
#
# Current context keys:
#   'maski'  – bool numpy array (nz, ny, nx), True = vortex grid point
#   'dx'     – float, x grid spacing (m)
#   'dy'     – float, y grid spacing (m)
#   'x'      – 1-D numpy array, x cell-centre coordinates (m)
#   'y'      – 1-D numpy array, y cell-centre coordinates (m)
#   'zu'     – 1-D numpy array, z-coordinates (m, may be non-uniform)
#   'u_cc'     – numpy array (nz, ny, nx), u interpolated to cell centres (m/s)
#   'v_cc'     – numpy array (nz, ny, nx), v interpolated to cell centres (m/s)
#   'w_cc'     – numpy array (nz, ny, nx), w interpolated to cell centres (m/s)
#   'ds_stagn' – xr.Dataset with u, v, w on their native staggered grids
# ---------------------------------------------------------------------------

def laske_tilavuus(konteksti: dict) -> float:
    '''Pyörteen tilavuus.

    Käyttää: 'maski', 'dx', 'dy', 'zu'
    '''
    maski = konteksti['maski']
    dx    = konteksti['dx']
    dy    = konteksti['dy']
    zu    = konteksti['zu']

    diffs = np.diff(zu)
    dz_full = np.append(diffs, diffs[-1])
    counts_per_layer = np.sum(maski, axis=(1, 2)).astype(float)
    return float(dx * dy * np.dot(counts_per_layer, dz_full))


def _valmistele_luuranko(konteksti: dict) -> None:
    '''Laskee luurankoon perustuvat jaetut väliarvot ja tallentaa ne kontekstiin.

    Kutsutaan kerran per aika-askel laske_pyörteen_ominaisuudet-funktiossa ennen
    per-quantity-funktioiden kutsumista. Funktiot laske_pituus, laske_paksuus ja
    laske_kaarevuus käyttävät tallennettuja arvoja; ne laskevat ne itse vain
    itsenäiskutsuissa (kun '_luuranko'-avain puuttuu kontekstista).

    Tallentaa konteksti['_luuranko']:
        None  — pyörteessä alle 3 hilapistettä
        dict  — avaimet: maski_uniform, dz_med, skel, edt, ordered_pts
                ordered_pts on None, jos luurangossa alle 2 pistettä

    Käyttää: 'maski', 'dx', 'dy', 'zu'
    '''
    from scipy.ndimage import distance_transform_edt, convolve
    try:
        from skimage.morphology import skeletonize
    except ImportError:
        raise ImportError(
            'scikit-image puuttuu. Asenna se komennolla: sudo apt install python3-skimage'
        )

    maski = konteksti['maski']
    dx    = konteksti['dx']
    dy    = konteksti['dy']
    zu    = konteksti['zu']

    if maski.sum() < 3:
        konteksti['_luuranko'] = None
        return

    z_idx_arr, y_idx_arr, x_idx_arr = np.where(maski)
    z0, z1 = int(z_idx_arr.min()), int(z_idx_arr.max()) + 1
    y0, y1 = int(y_idx_arr.min()), int(y_idx_arr.max()) + 1
    x0, x1 = int(x_idx_arr.min()), int(x_idx_arr.max()) + 1
    maski_crop = maski[z0:z1, y0:y1, x0:x1]
    zu_crop    = zu[z0:z1]

    dz_med    = float(np.median(np.diff(zu)))
    z_uniform = np.arange(zu_crop[0], zu_crop[-1] + dz_med * 0.5, dz_med) if len(zu_crop) > 1 else zu_crop.copy()
    z_idx     = np.clip(np.searchsorted(zu_crop, z_uniform, side='left'), 0, maski_crop.shape[0] - 1)
    maski_uniform = maski_crop[z_idx, :, :]

    skel     = skeletonize(maski_uniform).astype(bool)
    skel_pts = np.argwhere(skel)
    edt      = distance_transform_edt(maski_uniform, sampling=(dz_med, dy, dx))

    if skel_pts.shape[0] < 2:
        konteksti['_luuranko'] = {
            'maski_uniform': maski_uniform, 'dz_med': dz_med,
            'skel': skel, 'edt': edt, 'ordered_pts': None,
        }
        return

    pts_phys  = skel_pts * np.array([dz_med, dy, dx], dtype=float)
    kern      = np.ones((3, 3, 3), dtype=np.uint8)
    naap_lkm  = convolve(skel.astype(np.uint8), kern, mode='constant', cval=0)
    endpoints = np.where(naap_lkm[skel] <= 2)[0]
    start_idx = int(endpoints[0]) if len(endpoints) > 0 else 0

    N       = len(pts_phys)
    visited = np.zeros(N, dtype=bool)
    order   = []
    cur     = start_idx
    while len(order) < N:
        order.append(cur)
        visited[cur] = True
        dists = np.linalg.norm(pts_phys - pts_phys[cur], axis=1)
        dists[visited] = np.inf
        nxt = int(np.argmin(dists))
        if dists[nxt] == np.inf:
            break
        cur = nxt

    konteksti['_luuranko'] = {
        'maski_uniform': maski_uniform, 'dz_med': dz_med,
        'skel': skel, 'edt': edt, 'ordered_pts': pts_phys[order],
    }


def laske_pituus(konteksti: dict) -> float:
    '''Pyörteen luurankopituus (lähimmän naapurin polku isotrooppisessa hilassa).

    Käyttää: 'maski', 'dx', 'dy', 'zu'
    (tai konteksti['_luuranko'] jos esilaskettu)
    '''
    if '_luuranko' not in konteksti:
        _valmistele_luuranko(konteksti)
    lr = konteksti['_luuranko']
    if lr is None:
        return float('nan')
    ordered_pts = lr['ordered_pts']
    if ordered_pts is None or len(ordered_pts) < 2:
        return float('nan')
    return float(np.sum(np.linalg.norm(np.diff(ordered_pts, axis=0), axis=1)))


def laske_paksuus(konteksti: dict) -> float:
    '''Pyörteen keskimääräinen paksuus etäisyysmuunnoksen avulla.

    Paksuus = 2 × (etäisyysmuunnoksen keskiarvo luurankopisteissä).

    Käyttää: 'maski', 'dx', 'dy', 'zu'
    (tai konteksti['_luuranko'] jos esilaskettu)
    '''
    if '_luuranko' not in konteksti:
        _valmistele_luuranko(konteksti)
    lr = konteksti['_luuranko']
    if lr is None:
        return float('nan')
    skel_edt = lr['edt'][lr['skel']]
    return float(2.0 * np.mean(skel_edt)) if skel_edt.size > 0 else float('nan')


def laske_kaarevuus(konteksti: dict) -> float:
    '''Pyörteen keskimääräinen Mengerin kaarevuus luurankopisteissä.

    Käyttää: 'maski', 'dx', 'dy', 'zu'
    (tai konteksti['_luuranko'] jos esilaskettu)
    '''
    if '_luuranko' not in konteksti:
        _valmistele_luuranko(konteksti)
    lr = konteksti['_luuranko']
    if lr is None:
        return float('nan')
    ordered_pts = lr['ordered_pts']
    if ordered_pts is None or len(ordered_pts) < 3:
        return float('nan')

    nan = float('nan')
    kappas = []
    for i in range(1, len(ordered_pts) - 1):
        A = ordered_pts[i - 1]
        B = ordered_pts[i]
        C = ordered_pts[i + 1]
        a = np.linalg.norm(C - B)
        b = np.linalg.norm(B - A)
        c = np.linalg.norm(C - A)
        denom = a * b * c
        if denom > 0:
            area = 0.5 * np.linalg.norm(np.cross(C - A, B - A))
            kappas.append(4.0 * area / denom)
    return float(np.mean(kappas)) if kappas else nan


# ---------------------------------------------------------------------------
# Centroid helpers (not in registry — used internally for realised velocity)
# ---------------------------------------------------------------------------

def laske_kesk_x(konteksti: dict) -> float:
    '''Pyörteen massakeskipisteen x-koordinaatti.

    Käyttää: 'maski', 'x'
    '''
    maski = konteksti['maski']
    x     = konteksti['x']
    if not maski.any():
        return float('nan')
    _, _, x_idx = np.where(maski)
    return float(np.mean(x[x_idx]))


def laske_kesk_y(konteksti: dict) -> float:
    '''Pyörteen massakeskipisteen y-koordinaatti.

    Käyttää: 'maski', 'y'
    '''
    maski = konteksti['maski']
    y     = konteksti['y']
    if not maski.any():
        return float('nan')
    _, y_idx, _ = np.where(maski)
    return float(np.mean(y[y_idx]))


def laske_kesk_z(konteksti: dict) -> float:
    '''Pyörteen massakeskipisteen z-koordinaatti.

    Käyttää: 'maski', 'zu'
    '''
    maski = konteksti['maski']
    zu    = konteksti['zu']
    if not maski.any():
        return float('nan')
    z_idx, _, _ = np.where(maski)
    return float(np.mean(zu[z_idx]))


# ---------------------------------------------------------------------------
# Velocity functions
# ---------------------------------------------------------------------------

def laske_nopeus_enn_u(konteksti: dict) -> float:
    '''Pyörteen ennustettu u-nopeus: keskiarvo pyörresolujen yli.

    Käyttää: 'maski', 'u_cc'
    '''
    maski = konteksti['maski']
    u_cc  = konteksti['u_cc']
    if not maski.any():
        return float('nan')
    return float(np.nanmean(u_cc[maski]))


def laske_nopeus_enn_v(konteksti: dict) -> float:
    '''Pyörteen ennustettu v-nopeus: keskiarvo pyörresolujen yli.

    Käyttää: 'maski', 'v_cc'
    '''
    maski = konteksti['maski']
    v_cc  = konteksti['v_cc']
    if not maski.any():
        return float('nan')
    return float(np.nanmean(v_cc[maski]))


def laske_nopeus_enn_w(konteksti: dict) -> float:
    '''Pyörteen ennustettu w-nopeus: keskiarvo pyörresolujen yli.

    Käyttää: 'maski', 'w_cc'
    '''
    maski = konteksti['maski']
    w_cc  = konteksti['w_cc']
    if not maski.any():
        return float('nan')
    return float(np.nanmean(w_cc[maski]))


def laske_pyörteysmagnituudi(konteksti: dict) -> float:
    '''Pyörteisyysmagnituudin summa pyörresolujen yli.

    |ω| = √(ω₁² + ω₂² + ω₃²), missä ω = ∇×u lasketaan hilaavaisilla kentillä.

    Käyttää: 'maski', 'ds_stagn'
    '''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    omega = vorticity(konteksti['ds_stagn'])
    mag = np.sqrt(omega['omega_1'].values**2
                  + omega['omega_2'].values**2
                  + omega['omega_3'].values**2)
    return float(np.nansum(mag[maski]))


def laske_helisiteetti(konteksti: dict) -> float:
    '''Helisiteetin summa pyörresolujen yli: H = u·ω = u·ω₁ + v·ω₂ + w·ω₃.

    Nopeus käytetään interpoloituna solukeskipisteisiin; pyörteisyys lasketaan
    hilaavaisilla kentillä.

    Käyttää: 'maski', 'u_cc', 'v_cc', 'w_cc', 'ds_stagn'
    '''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    omega = vorticity(konteksti['ds_stagn'])
    hel = (konteksti['u_cc'] * omega['omega_1'].values
           + konteksti['v_cc'] * omega['omega_2'].values
           + konteksti['w_cc'] * omega['omega_3'].values)
    return float(np.nansum(hel[maski]))


def laske_kineettinen_energia(konteksti: dict) -> float:
    '''Pyörteen kineettinen energia: summa 0.5*(u²+v²+w²) pyörresolujen yli.

    Käyttää: 'maski', 'u_cc', 'v_cc', 'w_cc'
    '''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    u_cc = konteksti['u_cc']
    v_cc = konteksti['v_cc']
    w_cc = konteksti['w_cc']
    return float(np.nansum(0.5 * (u_cc[maski]**2 + v_cc[maski]**2 + w_cc[maski]**2)))


# ---------------------------------------------------------------------------
# Registry — add new quantities here
# ---------------------------------------------------------------------------

OMINAISUUDET: list = [
    # Geometry
    Ominaisuus('tilavuus',  laske_tilavuus,  'geometria', 'Tilavuus',              'm³'),
    Ominaisuus('pituus',    laske_pituus,    'geometria', 'Kokonaispituus',         'm'),
    Ominaisuus('paksuus',   laske_paksuus,   'geometria', 'Keskimääräinen paksuus', 'm'),
    Ominaisuus('kaarevuus', laske_kaarevuus, 'geometria', 'Kaarevuus',              'm⁻¹'),
    # Velocity — predicted (mean over vortex cells, dashed) and realised (centroid displacement / dt, solid)
    # All six share one subplot; linestyle distinguishes type, label distinguishes component.
    Ominaisuus('nopeus_enn_u', laske_nopeus_enn_u, 'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'u (enn.)', '--', 'C0'),
    Ominaisuus('nopeus_enn_v', laske_nopeus_enn_v, 'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'v (enn.)', '--', 'C1'),
    Ominaisuus('nopeus_enn_w', laske_nopeus_enn_w, 'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'w (enn.)', '--', 'C2'),
    Ominaisuus('nopeus_tot_u', None,               'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'u (tot.)', '-',  'C0'),
    Ominaisuus('nopeus_tot_v', None,               'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'v (tot.)', '-',  'C1'),
    Ominaisuus('nopeus_tot_w', None,               'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'w (tot.)', '-',  'C2'),
    # Kinetic energy and vorticity
    Ominaisuus('kineettinen_energia', laske_kineettinen_energia,  'dynamiikka', 'Kineettinen energia',     'm² s⁻²'),
    Ominaisuus('pyörteysmagnituudi',  laske_pyörteysmagnituudi,   'dynamiikka', 'Pyörteisyysmagnituudi',   's⁻¹'),
    Ominaisuus('helisiteetti',        laske_helisiteetti,         'dynamiikka', 'Helisiteetti',            'm s⁻²'),
]


# ---------------------------------------------------------------------------
# Wrapper and plotting
# ---------------------------------------------------------------------------

def laske_apu_ominaisuudet(konteksti: dict) -> dict:
    '''Laskee johdettujen ominaisuuksien vaatimat apusuureet (ei rekisterissä).

    Returns:
        dict avaimilla '_kesk_x', '_kesk_y', '_kesk_z'
    '''
    return {
        '_kesk_x': laske_kesk_x(konteksti),
        '_kesk_y': laske_kesk_y(konteksti),
        '_kesk_z': laske_kesk_z(konteksti),
    }


def laske_pyörteen_ominaisuudet(konteksti: dict) -> dict:
    '''Laskee kaikki rekisteröidyt pyörteen ominaisuudet yhdellä aika-askeleella.

    Rekisterin merkinnät, joilla funktio=None, jätetään välistä — niiden arvot
    täydennetään myöhemmin laske_johdetut_ominaisuudet-kutsulla.

    Args:
        konteksti: dict, sisältää laskennan tarvitsemat tiedot

    Returns:
        dict, avaimet OMINAISUUDET-rekisterin mukaan (ei None-funktion avaimia)
        + apuavaimet '_kesk_x', '_kesk_y', '_kesk_z'
    '''
    _valmistele_luuranko(konteksti)  # compute once; laske_pituus/paksuus/kaarevuus reuse it
    omn = {o.avain: o.funktio(konteksti) for o in OMINAISUUDET if o.funktio is not None}
    omn.update(laske_apu_ominaisuudet(konteksti))
    return omn


def laske_johdetut_ominaisuudet(ominaisuus_lista: list) -> None:
    '''Laskee johdetut ominaisuudet (toteutunut nopeus) ominaisuus_listaan.

    Kutsutaan sen jälkeen, kun kaikki aika-askelet on laskettu ja lista
    järjestetty ajan mukaan. Muokkaa listaa paikan päällä.

    Toteutunut nopeus lasketaan massakeskipisteen siirtymästä peräkkäisten
    aika-askelten välillä (keskeisdifferenssi sisäpisteissä, yksisuuntainen
    differenssi päätepisteissä).

    Käyttää avaimia: '_kesk_x', '_kesk_y', '_kesk_z', 'aika'
    Lisää avaimet:   'nopeus_tot_u', 'nopeus_tot_v', 'nopeus_tot_w'
    '''
    nan = float('nan')
    n = len(ominaisuus_lista)

    for i, d in enumerate(ominaisuus_lista):
        if n < 2:
            d['nopeus_tot_u'] = nan
            d['nopeus_tot_v'] = nan
            d['nopeus_tot_w'] = nan
            continue

        if i == 0:
            prev, nxt = ominaisuus_lista[0], ominaisuus_lista[1]
        elif i == n - 1:
            prev, nxt = ominaisuus_lista[n - 2], ominaisuus_lista[n - 1]
        else:
            prev, nxt = ominaisuus_lista[i - 1], ominaisuus_lista[i + 1]

        dt = nxt['aika'] - prev['aika']
        if dt == 0:
            d['nopeus_tot_u'] = nan
            d['nopeus_tot_v'] = nan
            d['nopeus_tot_w'] = nan
        else:
            d['nopeus_tot_u'] = (nxt['_kesk_x'] - prev['_kesk_x']) / dt
            d['nopeus_tot_v'] = (nxt['_kesk_y'] - prev['_kesk_y']) / dt
            d['nopeus_tot_w'] = (nxt['_kesk_z'] - prev['_kesk_z']) / dt


def piirra_ominaisuudet(ominaisuus_lista: list, kuvatiedostopohja: str,
                        kandidaatit_lista: list = None) -> None:
    '''Piirtää pyörteen ominaisuudet ajan funktiona, yksi PNG-tiedosto per teema.

    Useampi rekisterimerkintä voi jakaa saman kuvaajan asettamalla saman
    subplot_avain-arvon — tällöin kaikki merkinnät piirretään samaan akseliin
    ja selite näytetään automaattisesti.

    Args:
        ominaisuus_lista: list of dicts with keys 'aika' + OMINAISUUDET avaimet,
                          järjestettynä ajan mukaan
        kuvatiedostopohja: str, tiedostopohja ilman päätettä,
                           esim. 'tulokset/pyörre_ominaisuudet'
                           → 'tulokset/pyörre_ominaisuudet_geometria.png'
        kandidaatit_lista: optional list of lists of dicts (one inner list per
                           timestep, each dict a candidate vortex's properties);
                           plotted as 'x' markers without connecting lines.
    '''
    import matplotlib.pyplot as plt

    teemat: dict = {}
    for omn in OMINAISUUDET:
        teemat.setdefault(omn.teema, []).append(omn)

    ajat = [d['aika'] for d in ominaisuus_lista]
    for teema, lista in teemat.items():
        # Group quantities that share a subplot
        subplot_grupit: dict = {}  # group key → [Ominaisuus, ...]
        for omn in lista:
            gkey = omn.subplot_avain if omn.subplot_avain is not None else omn.avain
            subplot_grupit.setdefault(gkey, []).append(omn)

        n     = len(subplot_grupit)
        ncols = 2
        nrows = (n + 1) // 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
        axes_flat = np.array(axes).flatten()

        kand_flat = [d for step in kandidaatit_lista for d in step] if kandidaatit_lista else []
        for ax, (_, grp) in zip(axes_flat, subplot_grupit.items()):
            for omn in grp:
                arvot = [d.get(omn.avain, float('nan')) for d in ominaisuus_lista]
                ax.plot(ajat, arvot, label=omn.label, linestyle=omn.linestyle,
                        color=omn.vari)
                if kand_flat and omn.funktio is not None:
                    kand_ajat  = [d['aika'] for d in kand_flat]
                    kand_arvot = [d.get(omn.avain, float('nan')) for d in kand_flat]
                    ax.plot(kand_ajat, kand_arvot, 'x', color=omn.vari, zorder=3)
            ax.set_xlabel('Aika (s)')
            ax.set_ylabel(f'{grp[0].otsikko} ({grp[0].yksikkö})')
            ax.set_title(grp[0].otsikko)
            if any(o.label is not None for o in grp):
                ax.legend()

        for ax in axes_flat[n:]:
            ax.set_visible(False)
        fig.tight_layout()
        tiedosto = f'{kuvatiedostopohja}_{teema}.png'
        fig.savefig(tiedosto, dpi=150)
        plt.close(fig)
        print(f'Ominaisuuskuva tallennettu: {tiedosto}')

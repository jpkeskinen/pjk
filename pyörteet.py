#!/usr/bin/env python3

# Pyörteiden tunnistus ja rata-analyysi Q-kriteerin avulla.

# Jukka-Pekka Keskinen
# 2026

import sys
import xarray as xr
import numpy as np
from scipy.ndimage import label
from kentta import Q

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
    if debug:
        ds_pyörre2.to_netcdf('P2.nc')
    etmin = 10.0
    i_pyörre2 = np.nan
    ds_interpoloitup = xr.Dataset({v: ds_alue[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}).interp(
        xu=xr.DataArray(ds_alue.x.values, dims='x'),
        yv=xr.DataArray(ds_alue.y.values, dims='y'),
        zw_3d=xr.DataArray(ds_alue.zu_3d.values, dims='zu_3d')
    )
    for i in range(1, Pl + 1):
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
        ds_pyörre3 = xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).rename('pyörre').expand_dims('time')
        if debug:
            ds_pyörre3.to_netcdf('P3.nc')
            print(f'Valittu pyörre {i_pyörre2}')

        return ds_pyörre3

    else:
        return None


def laske_pyörteen_ominaisuudet(maski_np, dx, dy, zu_3d_vals):
    '''Laskee pyörteen geometriset ominaisuudet yhdellä aika-askeleella.

    Args:
        maski_np: bool numpy array, muoto (nz, ny, nx), True = pyörre
        dx: float, x-suunnan ruutukoko metreinä
        dy: float, y-suunnan ruutukoko metreinä
        zu_3d_vals: 1D numpy array, z-koordinaatit (voi olla epätasavälinen)

    Returns:
        dict avaimilla 'tilavuus', 'pituus', 'paksuus', 'kaarevuus'
        (float, NaN jos ei laskettavissa)
    '''
    from scipy.ndimage import distance_transform_edt, convolve

    nan = float('nan')

    # 1. Tilavuus (ilman väliaikaista suurta taulukkoa: summa per kerros)
    diffs = np.diff(zu_3d_vals)
    dz_full = np.append(diffs, diffs[-1])
    counts_per_layer = np.sum(maski_np, axis=(1, 2)).astype(float)
    tilavuus = float(dx * dy * np.dot(counts_per_layer, dz_full))

    if maski_np.sum() < 3:
        return {'tilavuus': tilavuus, 'pituus': nan, 'paksuus': nan, 'kaarevuus': nan}

    # 2. Rajaa maskki pyörteen ympärille ennen kalliita laskutoimituksia
    z_idx_arr, y_idx_arr, x_idx_arr = np.where(maski_np)
    z0, z1 = int(z_idx_arr.min()), int(z_idx_arr.max()) + 1
    y0, y1 = int(y_idx_arr.min()), int(y_idx_arr.max()) + 1
    x0, x1 = int(x_idx_arr.min()), int(x_idx_arr.max()) + 1
    maski_crop = maski_np[z0:z1, y0:y1, x0:x1]
    zu_3d_crop = zu_3d_vals[z0:z1]

    # 3. Resamplo isotrooppiselle hilavälistölle (vain rajatulla alueella)
    try:
        from skimage.morphology import skeletonize
    except ImportError:
        raise ImportError(
            'scikit-image puuttuu. Asenna se komennolla: sudo apt install python3-skimage'
        )

    dz_med = float(np.median(np.diff(zu_3d_vals)))
    if len(zu_3d_crop) > 1:
        z_uniform = np.arange(zu_3d_crop[0], zu_3d_crop[-1] + dz_med * 0.5, dz_med)
    else:
        z_uniform = zu_3d_crop.copy()
    nz_crop = maski_crop.shape[0]
    z_idx = np.searchsorted(zu_3d_crop, z_uniform, side='left')
    z_idx = np.clip(z_idx, 0, nz_crop - 1)
    maski_uniform = maski_crop[z_idx, :, :]

    # 5. Luuranko
    skel = skeletonize(maski_uniform).astype(bool)
    skel_pts = np.argwhere(skel)

    # 6. Paksuus etäisyysmuunnoksella
    edt = distance_transform_edt(maski_uniform, sampling=(dz_med, dy, dx))
    skel_edt = edt[skel]
    paksuus = float(2.0 * np.mean(skel_edt)) if skel_edt.size > 0 else nan

    if skel_pts.shape[0] < 2:
        return {'tilavuus': tilavuus, 'pituus': nan, 'paksuus': paksuus, 'kaarevuus': nan}

    # 7. Järjestä luurankopisteet poluksi lähimmän naapurin kävelyllä
    pts_phys = skel_pts * np.array([dz_med, dy, dx], dtype=float)

    kern = np.ones((3, 3, 3), dtype=np.uint8)
    naap_lkm = convolve(skel.astype(np.uint8), kern, mode='constant', cval=0)
    naap_skel = naap_lkm[skel]  # sisältää itse pisteen, joten päätepiste = 2
    endpoints = np.where(naap_skel <= 2)[0]
    start_idx = int(endpoints[0]) if len(endpoints) > 0 else 0

    N = len(pts_phys)
    visited = np.zeros(N, dtype=bool)
    order = []
    cur = start_idx
    while len(order) < N:
        order.append(cur)
        visited[cur] = True
        dists = np.linalg.norm(pts_phys - pts_phys[cur], axis=1)
        dists[visited] = np.inf
        nxt = int(np.argmin(dists))
        if dists[nxt] == np.inf:
            break
        cur = nxt

    ordered_pts = pts_phys[order]

    # 8. Pituus
    pituus = float(np.sum(np.linalg.norm(np.diff(ordered_pts, axis=0), axis=1)))

    # 9. Kaarevuus (Mengerin kaarevuus)
    if len(ordered_pts) >= 3:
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
        kaarevuus = float(np.mean(kappas)) if kappas else nan
    else:
        kaarevuus = nan

    return {'tilavuus': tilavuus, 'pituus': pituus, 'paksuus': paksuus, 'kaarevuus': kaarevuus}


def piirra_ominaisuudet(ominaisuus_lista, kuvatiedosto):
    '''Piirtää pyörteen ominaisuudet ajan funktiona ja tallentaa PNG-tiedostoon.

    Args:
        ominaisuus_lista: list of dicts with keys 'aika', 'tilavuus', 'pituus',
                          'paksuus', 'kaarevuus', järjestettynä ajan mukaan
        kuvatiedosto: str, tulostiedoston nimi (.png)
    '''
    import matplotlib.pyplot as plt

    ajat = [d['aika'] for d in ominaisuus_lista]
    tilavuudet = [d['tilavuus'] for d in ominaisuus_lista]
    pituudet = [d['pituus'] for d in ominaisuus_lista]
    paksuudet = [d['paksuus'] for d in ominaisuus_lista]
    kaarevuudet = [d['kaarevuus'] for d in ominaisuus_lista]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    axes[0, 0].plot(ajat, tilavuudet)
    axes[0, 0].set_xlabel('Aika (s)')
    axes[0, 0].set_ylabel('Tilavuus (m³)')
    axes[0, 0].set_title('Tilavuus')

    axes[0, 1].plot(ajat, pituudet)
    axes[0, 1].set_xlabel('Aika (s)')
    axes[0, 1].set_ylabel('Pituus (m)')
    axes[0, 1].set_title('Kokonaispituus')

    axes[1, 0].plot(ajat, paksuudet)
    axes[1, 0].set_xlabel('Aika (s)')
    axes[1, 0].set_ylabel('Paksuus (m)')
    axes[1, 0].set_title('Keskimääräinen paksuus')

    axes[1, 1].plot(ajat, kaarevuudet)
    axes[1, 1].set_xlabel('Aika (s)')
    axes[1, 1].set_ylabel('Kaarevuus (m⁻¹)')
    axes[1, 1].set_title('Kaarevuus')

    fig.tight_layout()
    fig.savefig(kuvatiedosto, dpi=150)
    plt.close(fig)
    print(f'Ominaisuuskuva tallennettu: {kuvatiedosto}')

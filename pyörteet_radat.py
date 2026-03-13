#!/usr/bin/env python

# Skripti tunnistaa pyörteet Q-kriteerin avulla ja laskee niiden
# sijainnit ajan yli.

# Jukka-Pekka Keskinen
# 2026

import argparse
import sys
import xarray as xr
import numpy as np
from scipy.ndimage import label
from pjk import Q
from tqdm import tqdm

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
    monta pistettä pyörteen pitää sisältää, jotta se säilyy.'''
    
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

    uxk = np.array([xrds['x'].where(xrpi==pin).mean(('x','y','zu_3d'), skipna=True),
                   xrds['y'].where(xrpi==pin).mean(('x','y','zu_3d'), skipna=True),
                   xrds['zu_3d'].where(xrpi==pin).mean(('x','y','zu_3d'), skipna=True) ]).squeeze()
    uxma = np.array([xrds['x'].where(xrpi==pin).max(('x','y','zu_3d'), skipna=True),
                     xrds['y'].where(xrpi==pin).max(('x','y','zu_3d'), skipna=True),
                     xrds['zu_3d'].where(xrpi==pin).max(('x','y','zu_3d'), skipna=True) ]).squeeze()
    uxmi = np.array([xrds['x'].where(xrpi==pin).min(('x','y','zu_3d'), skipna=True),
                        xrds['y'].where(xrpi==pin).min(('x','y','zu_3d'), skipna=True),
                        xrds['zu_3d'].where(xrpi==pin).min(('x','y','zu_3d'), skipna=True) ]).squeeze()
    uvk = np.array([xrds['u'].where(xrpi==pin).mean(('x','y','zu_3d'), skipna=True),
                   xrds['v'].where(xrpi==pin).mean(('x','y','zu_3d'), skipna=True),
                   xrds['w'].where(xrpi==pin).mean(('x','y','zu_3d'), skipna=True) ]).squeeze()
    
    return uxk, uxma, uxmi, uvk


def etsi_edellinen(ds_interpoloitu, ds_palm, ds_pyörre, i_pyörre,aika,debug=False,Qa=0.5,Q_koko=100):
    '''Etsii edeltävästä aika-askeleesta vastaavaan pyörteen.

    Args:
        ds_interpoloitu: xarray Dataset, joka sisältää Palm-tiedot interpoloituna koppien keskipisteisiin.
        ds_pyörre: xarray DataArray, joka sisältää indeksoidut pyörteet.
        i_pyörre: int, pyörteen indeksi, jota seurataan.
        aika: int, aika-askeleen indeksi, josta etsitään edeltävää pyörrettä.

    '''

    # Aika-askel
    dt = ds_palm.time.isel(time=aika).data - ds_palm.time.isel(time=(aika-1)).data
    
    # Lasketaan puolivälisijainti taaksepäin 
    xk0, xma0, xmi0, vk0 = sijainti_ja_nopeus(ds_interpoloitu.isel(time=aika), ds_pyörre, i_pyörre)
    xk1 = xk0 - 0.5*vk0*dt
    xma1 = xma0 - 0.5*vk0*dt
    xmi1 = xmi0 - 0.5*vk0*dt

    xd = xma1 - xmi1
        
    del xk0
    del xma0
    del xmi0
    del vk0
  
    # Katsotaan minne edeltävän aika-askeleen pyörteet päätyvät
    QD = Q(ds_palm.isel(time=(aika-1)).sel(
        x=slice(xmi1[0]-xd[0],xma1[0]+xd[0]),xu=slice(xmi1[0]-xd[0],xma1[0]+xd[0]),
        y=slice(xmi1[1]-xd[1],xma1[1]+xd[1]),yv=slice(xmi1[1]-xd[1],xma1[1]+xd[1]),
        zu_3d=slice(xmi1[2]-xd[2],xma1[2]+xd[2]),zw_3d=slice(xmi1[2]-xd[2],xma1[2]+xd[2]))
           ).drop_vars(['xu','yv','zw_3d'])    
    Pnk, _ = label(xr.where(QD>Qa,1,0))    
    Pn, Pl = harvennus(Pnk, max(1,int(Q_koko)))
    ds_pyörre2 = xr.DataArray(Pn,coords=QD.coords,dims=QD.dims).expand_dims('time')
    if debug:
        ds_pyörre2.to_netcdf('P2.nc')
    etmin = 10.0
    i_pyörre2 = np.nan
    ds_interpoloitup = ds_interpoloitu.isel(time=(aika-1)).sel(
        x=slice(xmi1[0]-xd[0],xma1[0]+xd[0]),y=slice(xmi1[1]-xd[1],xma1[1]+xd[1]),
        zu_3d=slice(xmi1[2]-xd[2],xma1[2]+xd[2]))
    for i in tqdm(range(1,Pl+1), desc=f'Aika-askel {aika-1}'):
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
        
    
if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Tunnistaa pyörteet Q-kriteerin avulla ja seuraa niiden ratoja ajassa taaksepäin.')
    parser.add_argument('tiedosto', help='PALM-tulostiedosto (NetCDF)')
    parser.add_argument('-q', '--Qa', type=float, default=0.5,
                        help='Q-kriteerin kynnysarvo (oletus: 0.5)')
    parser.add_argument('-k', '--Qk', type=int, default=100,
                        help='Pyörteen minimikoko hilapisteinä (oletus: 100)')
    parser.add_argument('-p', '--pyörre', type=int, default=10,
                        help='Seurattavan pyörteen kokojärjestysnumero, 1=suurin (oletus: 10)')
    parser.add_argument('-d', '--debug', action='store_true',
                        help='Tallenna välivaiheet tiedostoihin P0.nc–P3.nc')
    args = parser.parse_args()

    Qa = args.Qa
    Qk = args.Qk
    debug = args.debug
    pyörre_sija = args.pyörre

    if pyörre_sija < 1:
        print('Virhe: --pyörre täytyy olla vähintään 1.')
        sys.exit(1)

    with xr.open_dataset(args.tiedosto, decode_timedelta=False, chunks={'time':1}) as dss:
        tarkista_syötetiedosto(dss)
        ds = dss.compute()
        # Lasketaan interpoloitu versio myöhemmän laskennan nopeuttamiseksi.
        dsi = dss.interp(xu=ds.x,yv=ds.y,zw_3d=ds.zu_3d).compute()
        
        print(f'Aika-askel: {ds.time.isel(time=-1).data - ds.time.isel(time=-2).data:.1f} s')
        
        # Valitaan seurattava pyörre viimeisestä ajanhetkestä.
        QD = Q(ds.isel(time=-1)).drop_vars(['xu','yv','zw_3d'])
        Pnk, _ = label(xr.where(QD>Qa,1,0))
        Pn, Pl = harvennus(Pnk, Qk)
        if pyörre_sija > Pl:
            print(f'Virhe: --pyörre={pyörre_sija}, mutta löytyi vain {Pl} pyörrettä '
                  f'(Qa={Qa}, Qk={Qk}).')
            sys.exit(1)
        pilkm = np.zeros(Pl)
        for i in range(1,Pl+1):
            pilkm[i-1] = np.count_nonzero(Pn==i)
        pi = np.argmax(pilkm==np.sort(pilkm)[-pyörre_sija])+1
        print(f'Valittu pyörre: kokosija {pyörre_sija}/{Pl}, koko {int(pilkm[pi-1])} hilapistettä.')
        if debug:
            xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).to_netcdf('P0.nc')
        Pn[Pn!=pi] = 0
        Pxr = xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).expand_dims('time')
        if debug:
            Pxr.to_netcdf('P1.nc')
    
        j = 1
        jatkuu = True
        Pxr_uusi = Pxr.copy()
        print('Etsitään pyörteitä.')
        while j<(dsi.time.size) and jatkuu:    
            Pxr_uusi = etsi_edellinen(
                dsi, ds, Pxr_uusi, pi, -j, Q_koko=int(Qk/5),  debug=debug)
            if Pxr_uusi is None:
                jatkuu = False
            else:
                Pxr = xr.concat([Pxr_uusi, Pxr], dim='time')
                Pxr_uusi = Pxr[0].copy()
                j += 1

        Pxr.to_netcdf('P.nc')

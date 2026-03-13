#!/usr/bin/env python

# Skripti tunnistaa pyörteet Q-kriteerin avulla ja laskee niiden
# sijainnit ajan yli.

# Jukka-Pekka Keskinen
# 2026

import xarray as xr
import numpy as np
from scipy.ndimage import label
from pjk import Q
from tqdm import tqdm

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

    Qa = 0.5
    Qk = 100
    debug = False
    
    with xr.open_dataset('D_N02_pieni.nc',decode_timedelta=False,chunks={'time':1}) as dss:
        ds = dss.compute()
        # Lasketaan interpoloitu versio myöhemmän laskennan nopeuttamiseksi.
        dsi = dss.interp(xu=ds.x,yv=ds.y,zw_3d=ds.zu_3d).compute()
        
        print('Aika-askel: ', ds.time.isel(time=-1).data - ds.time.isel(time=-2).data)
        
        # Valitaan toiseksi suurin pyörre viimeisestä ajanhetkestä.
        QD = Q(ds.isel(time=-1)).drop_vars(['xu','yv','zw_3d'])
        Pnk, _ = label(xr.where(QD>Qa,1,0))
        Pn, Pl = harvennus(Pnk, Qk)
        pi = -1
        pilkm = np.zeros(Pl)        
        for i in range(1,Pl+1):
            pilkm[i-1] = np.count_nonzero(Pn==i)
        pi = np.argmax(pilkm==np.sort(pilkm)[-10])+1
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

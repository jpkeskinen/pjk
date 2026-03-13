#!/usr/bin/env python

# Kirjasto Palm-tulosten jälkikäsittelyä varten.

# Jukka-Pekka Keskinen
# 11/2025

import xarray as xr
from tqdm import tqdm

def Q(ds):
    '''Laskee Palm-kentästä Q-kriteerin.'''

    qda = -0.5*( ds['u'].differentiate('xu').interp(xu=ds.x)**2
                 + ds['v'].differentiate('yv').interp(yv=ds.y)**2
                 + ds['w'].differentiate('zw_3d').interp(zw_3d=ds.zu_3d)**2
                 + 2*( ds['u'].differentiate('y').interp(xu=ds.x)
                       * ds['v'].differentiate('x').interp(yv=ds.y) )
                 + 2*( ds['u'].differentiate('zu_3d').interp(xu=ds.x)
                       * ds['w'].differentiate('x').interp(zw_3d=ds.zu_3d) )
                 + 2*( ds['v'].differentiate('zu_3d').interp(yv=ds.y)
                       * ds['w'].differentiate('y').interp(zw_3d=ds.zu_3d) ) )
    
    qda.name = 'Q'
    
    return qda
    
def topo3d(dspids, dsdata, tinimi=None):
    '''Luo topografiamaskin netCDF-muodossa PIDS_STATIC-tiedoston ja
    annetun 3D-DATA-tiedoston pohjalta.

    HUOM! Tämä tulee käännettynä. Akseleita pitää vielä säätää. Tämän
    lisäksi muuttuja jää nimemättä.
    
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
    
    topo =(th < tz).astype('float32')

    if tinimi is not None:
        topo.to_netcdf(tinimi)
    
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

    for i in tqdm(range(len(lad.x))):
        for j in range(len(lad.y)):
            lad[:,j,i] = lad[:,j,i].shift(zu_3d= int(abs(lad.zu_3d-mk[i,j]).argmin()),
                                          fill_value=0.0)

    if ladnimi is not None:
        lad.to_netcdf(ladnimi)
    
    return lad    

def zi(dspr,aika=-1):
    '''Laskee Palmin profiilidatasta inversiokorkeuden ja sen
    indeksin.'''
    zii = dspr['wtheta'].isel(time=aika).argmin().data
    return dspr.zwtheta[zii].data, zii

def wt(dspr,aika=-1,zii=None):
    '''Laskee Palmin profiilidatasta w_*:n eli konvektiivisen
    nopesskaalan eli Deardorffin nopesskaalan.'''

    if zii is None:
        zi, zii = zi(dspr,aika=aika)
    else:
        zi = zi(dspr,aika=aika)[0]

    return np.cbrt(zi*dspr['wtheta'].isel(
        {'time':aika,'zwtheta':zii}).data*9.81/dspr['theta'].isel(
            time=aika,ztheta=zii).data)

def ut(dspr,aika=-1,zii=None):
    '''Laskee Palmin profiilidatasta u_*:n eli kitkanopeuden.'''

    if zii is None:
        zi, zii = zi(dspr,aika=aika)
    else:
        zi = zi(dspr,aika=aika)[0]

    return np.sqrt(-dspr['wu'].isel({'time':aika,'zwtheta':zii}).data)

def Retr(ds):
    '''Laskee Palm-kentästä Reynoldsin jännitystermien
    kuljetustermit. Tässä oletetaan, että Taylorin hypoteesi pätee
    vaakasuunnassa.
    
    ds: xarray Dataset, joka sisältää Palm-kentän datan.

    '''
    # Turbulentit kuljetustermit
    return xr.merge([ (ds['u']**3).mean(dim=['xu','y']).rename('uuu'),
                    (ds['u'].interp(xu=ds.x)**2 * ds['v'].interp(yv=ds.y)
                     ).drop_vars(['xu','yv']).mean(dim=['x','y']).rename('uuv'),
                    (ds['u'].interp(xu=ds.x)**2 * ds['w'].interp(zw_3d=ds.zu_3d)
                     ).drop_vars(['xu','zw_3d']).mean(dim=['x','y']).rename('uuw'),
                    (ds['v']**3).mean(dim=['x','yv']).rename('vvv'),
                    (ds['v'].interp(yv=ds.y)**2 * ds['u'].interp(xu=ds.x)
                     ).drop_vars(['xu','yv']).mean(dim=['x','y']).rename('vvu'),
                    (ds['v'].interp(yv=ds.y)**2 * ds['w'].interp(zw_3d=ds.zu_3d)
                     ).drop_vars(['yv','zw_3d']).mean(dim=['x','y']).rename('vvw'),
                    (ds['w'].interp(zw_3d=ds.zu_3d)**3).mean(dim=['x','y']
                                                             ).drop_vars('zw_3d').rename('www'),
                    (ds['w'].interp(zw_3d=ds.zu_3d)**2 * ds['u'].interp(xu=ds.x)
                     ).drop_vars(['xu','zw_3d']).mean(dim=['x','y']).rename('wwu'),
                    (ds['w'].interp(zw_3d=ds.zu_3d)**2 * ds['v'].interp(yv=ds.y)
                     ).drop_vars(['yv','zw_3d']).mean(dim=['x','y']).rename('wwv'),
                  (ds['u'].interp(xu=ds.x)*ds['v'].interp(yv=ds.y)
                   *ds['w'].interp(zw_3d=ds.zu_3d)
                   ).drop_vars(['xu','yv','zw_3d']).mean(dim=['x','y']).rename('uvw') ])
                     

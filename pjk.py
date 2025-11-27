#!/usr/bin/env python

# Kirjasto Palm-tulosten jälkikäsittelyä varten.

# Jukka-Pekka Keskinen
# 11/2025

import xarray as xr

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

    Args:
        dpidss: xarray Dataset, joka sisältää PIDS_STATIC-tiedoston datan.
        dsdata: xarray Dataset, joka sisältää 3D-DATA-tiedoston datan.
        tinimi: Topografiatiedoston nimi. Tallennetaan, jos määritetty.
    '''

    th = (dspids['zt'] - dspids['zt'].min()).interp(
        x=dsdata.x,y=dsdata.y,method='nearest',kwargs={'fill_value':'extrapolate'})

    tz = dsdata.zu_3d[dsdata.zu_3d<(dspids['zt'].max()-dspids['zt'].min())]
    
    topo =(th < tz).astype('float32')

    if tinimi is not None:
        topo.to_netcdf(tinimi)
    
    return topo
    
    

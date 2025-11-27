#!/usr/bin/env python

# Kirjasto Palm-tulosten jälkikäsittelyä varten.

# Jukka-Pekka Keskinen
# 11/2025

import xarray as xr

def Q(ds):
    '''Laskee Palm-kentästä Q-kriteerin.'''

    qda = ( ds['u'].differentiate('xu').interp(xu=ds.x)**2
            + ds['v'].differentiate('yv').interp(yv=ds.y)**2
            + ds['w'].differentiate('zw_3d').interp(zw_3d=ds.zu_3d)**2
            + 2*ds['u'].differentiate('y').interp(xu=ds.x)*ds['v'].differentiate('x').interp(yv=ds.y)
            + 2*ds['u'].differentiate('zu_3d').interp(xu=ds.x)*ds['w'].differentiate('x').interp(zw_3d=ds.zu_3d)
            + 2*ds['v'].differentiate('zu_3d').interp(yv=ds.y)*ds['w'].differentiate('y').interp(zw_3d=ds.zu_3d) )
    qda.name = 'Q'
    
    return qda
    

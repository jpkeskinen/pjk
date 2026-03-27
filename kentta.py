#!/usr/bin/env python3

# Kenttäanalyysi: Q-kriteeri ja Reynoldsin jännitystermit.

# Jukka-Pekka Keskinen
# 2025–2026

import numpy as np
import xarray as xr


def Q(ds, verbose=False):
    '''Laskee Palm-kentästä Q-kriteerin.

    Q = −½(SᵢⱼSᵢⱼ − ΩᵢⱼΩᵢⱼ), missä S on venymänopeustensori ja
    Ω pyörimisnopeustensori. Positiivinen Q merkitsee pyörrevyöhykettä.
    '''

    if verbose:
        print('Lasketaan Q.')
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


def Retr(ds):
    '''Laskee Palm-kentästä Reynoldsin jännitystermien kuljetustermit.

    Oletetaan, että Taylorin hypoteesi pätee vaakasuunnassa.
    Palautetaan 10 kolmannen momentin kuljetustermiä:
      uuu, uuv, uuw, vvv, vvu, vvw, www, wwu, wwv, uvw.

    ds: xarray Dataset, joka sisältää Palm-kentän datan.
    '''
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

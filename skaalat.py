#!/usr/bin/env python3

# Rajakerroskaalat: inversiokerroskorkeus, konvektiivinen nopeusskaalaa ja
# kitkanopeus.

# Jukka-Pekka Keskinen
# 2025–2026

"""Calculate boundary-layer height and velocity scales."""

import numpy as np


def zi(dspr, aika=-1):
    '''Laskee Palmin profiilidatasta inversiokorkeuden ja sen
    indeksin.'''
    zii = dspr['wtheta'].isel(time=aika).argmin().data
    return dspr.zwtheta[zii].data, zii


def wt(dspr, aika=-1, zii=None):
    '''Laskee Palmin profiilidatasta w_*:n eli konvektiivisen
    nopesskaalan eli Deardorffin nopesskaalan.

    Määritelmä: w_* = (g/θ · <w'θ'>_s · zi)^(1/3), Deardorff (1970).
    '''

    if zii is None:
        zi_value, zii = zi(dspr, aika=aika)
    else:
        zi_value = zi(dspr, aika=aika)[0]

    return np.cbrt(zi_value*dspr['wtheta'].isel(
        {'time':aika,'zwtheta':zii}).data*9.81/dspr['theta'].isel(
            time=aika,ztheta=zii).data)


def ut(dspr, aika=-1, zii=None):
    '''Laskee Palmin profiilidatasta u_*:n eli kitkanopeuden.'''

    if zii is None:
        _, zii = zi(dspr, aika=aika)

    return np.sqrt(-dspr['wu'].isel({'time':aika,'zwtheta':zii}).data)

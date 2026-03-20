#!/usr/bin/env python

# Patchec-tulosten pyörreanalyysiskripti jolla lasketaan
# Q-kynnysarvoilla saatavian pyörteiden lukumäärät

# Jukka-Pekka Keskinen
# 2/2026

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import label
from kentta import Q
from tqdm import tqdm
from dask.diagnostics import ProgressBar

QQ = Q(xr.open_dataset('DATA_3D_NETCDF_N02',decode_timedelta=True).isel(time=1))
                   # chunks={'time':1,'x':64,'xu':64,'y':64,'yv':64,'zu_3d':16,'zw_3d':16})

#QQ = Q(D.isel(time=0)).compute()

xx = np.arange(0.0,QQ.max().item(),0.1)
    
yy = np.zeros_like(xx)
j = 0

print('Lasketaan pyörteiden lukumäärät eri kynnysarvoilla...')
for i in tqdm(xx):
    la, nf = label(xr.where(QQ>i,1,0))
    yy[j] = nf
    j += 1

plt.plot(xx,yy)
plt.xlabel('Kynnysarvo')
plt.ylabel('Pyörteiden lukumäärä')
plt.savefig('pyörteet_lkm.png')
plt.close()

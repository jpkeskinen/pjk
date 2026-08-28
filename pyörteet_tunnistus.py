#!/usr/bin/env python3
"""Vortex detection and counting using Q-criterion.

This module handles the detection side of the vortex analysis pipeline:
- Input validation
- Connected-component labelling and small-vortex pruning
- Counting vortices as a function of Q-threshold
- Computing per-vortex velocity statistics
- Querying vortices within a spatial bounding box
"""

import sys

import numpy as np
import xarray as xr
from scipy.ndimage import label

# Required variables and coordinates for Q-criterion calculation
# These must be present in all input files for proper vortex identification
PAKOLLISET_MUUTTUJAT = ['u', 'v', 'w']
PAKOLLISET_KOORDINAATIT = ['x', 'y', 'zu_3d', 'xu', 'yv', 'zw_3d', 'time']


def tarkista_syötetiedosto(ds):
    '''Validates that input file contains all required variables and coordinates.

    This function checks that the NetCDF dataset contains:
    - All necessary velocity components (u, v, w)
    - All coordinate arrays required for Q-criterion calculation
    - At least two timesteps (required for backward tracking)

    Args:
        ds: xarray Dataset containing the data to be checked.

    Raises:
        SystemExit: If required variables, coordinates, or timesteps are missing.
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
    '''Filters out small vortices by removing regions smaller than minimum size.

    This function removes connected components (vortices) that contain fewer
    than harvennus_koko grid points. This is commonly used to eliminate noise
    and very small vortices from the identified vortex field.

    Algorithm:
      1. Use np.bincount to count occurrences of each label in one pass
      2. Create boolean mask for regions with size >= harvennus_koko
      3. Apply mask and re-label to get final filtered vortex field

    Args:
        la: numpy array (label field), where each unique value > 0 represents a vortex
        harvennus_koko: int, minimum number of grid points required to keep a vortex

    Returns:
        la1: numpy array (filtered label field), same shape as input
        nf1: int, number of vortices remaining after filtering
    '''
    # Count occurrences of each label using bincount (fast, vectorized operation)
    kk = np.bincount(la.ravel()) > harvennus_koko
    kk[0] = False  # Background label 0 is never a vortex
    la1, nf1 = label(kk[la])
    return la1, nf1


def laske_pyörremäärät(QQ, askel=0.1, kynnykset=None):
    '''Computes vortex count as a function of Q-criterion threshold.

    Args:
        QQ: xarray DataArray, Q-criterion field (3D or higher dimensional)
        askel: float, threshold step size when generating automatic thresholds
        kynnykset: numpy array, optional pre-computed thresholds (if None, auto-generate)

    Returns:
        kynnykset: numpy array, Q-threshold values used
        lkm: numpy array, number of vortices detected at each threshold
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


def _bincount_vel_by_label(labels_ravel, uh_field, uv_field, nf):
    """Computes per-label mean velocities using np.bincount.

    Returns: (uh, uv, counts) arrays for labels 1..nf.
    """
    mask     = labels_ravel > 0
    labels_m = labels_ravel[mask]
    counts   = np.bincount(labels_m)
    uh = np.bincount(labels_m, weights=uh_field[mask])[1:nf+1] / counts[1:nf+1]
    uv = np.bincount(labels_m, weights=uv_field[mask])[1:nf+1] / counts[1:nf+1]
    return uh, uv, counts[1:nf+1]


def laske_pyörrenopeudet(ds, QD, Qa=0.5, Qk=1):
    """Computes horizontal and vertical velocity statistics for identified vortices.

    For each identified vortex, this function calculates:
    - Horizontal velocity magnitude: sqrt(u^2 + v^2)
    - Vertical (axial) velocity: w

    Uses efficient vectorized operations with np.bincount to avoid explicit loops.

    Args:
        ds: xarray Dataset, velocity field data
        QD: xarray DataArray, Q-criterion field (defines vortex locations)
        Qa: float, Q-threshold value (default: 0.5)
        Qk: int, minimum vortex size in grid points (default: 1)

    Returns:
        uh: numpy array, horizontal velocity magnitudes (m/s) for each vortex
        uv: numpy array, vertical velocity magnitudes (m/s) for each vortex
    """
    la, nf = label(xr.where(QD > Qa, 1, 0))
    if nf == 0:
        return np.array([]), np.array([])
    dsuh = np.sqrt(ds['u'].interp(xu=ds.x)**2 + ds['v'].interp(yv=ds.y)**2)
    dsuv = ds['w'].interp(zw_3d=ds.zu_3d)
    uh, uv, counts = _bincount_vel_by_label(
        la.ravel(), dsuh.data.ravel(), dsuv.data.ravel(), nf,
    )
    if Qk > 1:
        valid = counts >= Qk
        uh, uv = uh[valid], uv[valid]
    return uh, uv


def etsi_alueen_pyörteet(Pn, QD, alue):
    '''Finds all vortices within a specified bounding box.

    This function extracts vortex labels that have at least one grid point
    within the specified 3D rectangular region.

    Args:
        Pn: numpy array, labeled vortex field (output from harvennus)
        QD: xarray DataArray, Q-criterion field (provides coordinate information)
        alue: tuple (xmin, xmax, ymin, ymax, zmin, zmax), bounding box coordinates

    Returns:
        list: Sorted list of vortex labels (integers > 0) found in the region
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

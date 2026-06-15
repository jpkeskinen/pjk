#!/usr/bin/env python3

# ============================================================================
# PYÖRTEIDEN TUNNISTUS JA RATA-ANALYYSI Q-KRITEERIN AVULLA
# ============================================================================
#
# Moduuli: pyörteet.py
# Tekijä: Jukka-Pekka Keskinen
# Vuosi: 2026
#
# KUVAUS:
#   Tämä moduuli tarjoaa vortex identification ja backward time-tracking 
#   funktiot PALM CFD-simulaatioiden jälkikäsittelyyn. Moduuli käyttää 
#   Q-kriteeriä vortexien havaitsemiseen ja tarkistaa niiden identiteetin 
#   seuraavissa aika-askelissa kaksivaiheisen ennuste-sovitus-algoritmin 
#   avulla.
#
# PÄÄALGORITMIT:
#
#   1. VORTEX IDENTIFICATION:
#      - Q-kriteeri lasketaan nopeus-gradienttikentästä
#      - Kynnysarvo Q > Qa määrittelee vortex-alueet
#      - Yhdistetyt komponentit tunnistetaan scipy.ndimage.label-funktiolla
#      - Pienempiä vortexeja poistetaan kokokynnyksellä Qk
#
#   2. BACKWARD-IN-TIME TRACKING (etsi_edellinen):
#      Kahden vaiheen algoritmi vortexin seuraamiseksi ajassa taaksepäin:
#
#      VAIHE 1 - Ennuste (prediction):
#        - Nykyisen vortexin keskipiste interpoloidaan taaksepäin 
#          puolella aikavaiheella (dt/2) nopeuskentän avulla
#        - Tämä antaa odotetun sijainnin edellisessä aika-askeleessa (xk1)
#
#      VAIHE 2 - Sovitus (matching):
#        - Edellisen aika-askeleen kaikista vortexeista lasketaan ennustetut
#          sijainnit eteenpäin puolella aikavaiheella (dt/2)
#        - Valitaan vortex, jonka ennustettu sijainti on lähinnä xk1:tä
#        - Pisteytys perustuu: etäisyyteen, tilavuuteen, kineettiseen 
#          energiaan ja pyörteysmagnituudiin
#
#   3. GEOMETRIC PROPERTIES:
#      - Yksittäiselle vortexille voidaan laskea geometrisia ja fysikaalisia
#        ominaisuuksia (esim. tilavuus, luurankopituus, helisiteetti, energia)
#      - Ominaisuudet voidaan visualisoida ajan funktiona
#
# ============================================================================

import sys
import xarray as xr
import numpy as np
from scipy.ndimage import label
from kentta import Q, vorticity
from typing import NamedTuple, Callable

# Required variables and coordinates for Q-criterion calculation
# These must be present in all input files for proper vortex identification
PAKOLLISET_MUUTTUJAT = ['u', 'v', 'w']  # Velocity components
PAKOLLISET_KOORDINAATIT = ['x', 'y', 'zu_3d', 'xu', 'yv', 'zw_3d', 'time']  # Grid coordinates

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
    # Check for missing velocity components
    puuttuvat_muuttujat = [m for m in PAKOLLISET_MUUTTUJAT if m not in ds]
    # Check for missing coordinate arrays
    puuttuvat_koordinaatit = [k for k in PAKOLLISET_KOORDINAATIT if k not in ds.coords]

    # Collect error messages
    virheet = []
    if puuttuvat_muuttujat:
        virheet.append(f'Puuttuvat muuttujat: {", ".join(puuttuvat_muuttujat)}')
    if puuttuvat_koordinaatit:
        virheet.append(f'Puuttuvat koordinaatit: {", ".join(puuttuvat_koordinaatit)}')

    # Print error messages and exit if any issues found
    if virheet:
        print('Virhe: Syötetiedosto ei sisällä kaikkia tarvittavia kenttiä.')
        for v in virheet:
            print(f'  {v}')
        print(f'Pakolliset muuttujat: {", ".join(PAKOLLISET_MUUTTUJAT)}')
        print(f'Pakolliset koordinaatit: {", ".join(PAKOLLISET_KOORDINAATIT)}')
        sys.exit(1)

    # Backward tracking requires at least 2 timesteps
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
    
    This efficient implementation avoids explicit loops and is much faster
    than iterating through individual labels.
    
    Args:
        la: numpy array (label field), where each unique value > 0 represents a vortex
        harvennus_koko: int, minimum number of grid points required to keep a vortex
    
    Returns:
        la1: numpy array (filtered label field), same shape as input
        nf1: int, number of vortices remaining after filtering
    '''
    # Count occurrences of each label using bincount (fast, vectorized operation)
    # kk is a boolean array where kk[i] = True if label i has >= harvennus_koko points
    kk = np.bincount(la.ravel()) > harvennus_koko
    kk[0] = False  # Background (label 0) should not be counted as a vortex
    
    # Apply the size filter and re-label the remaining vortices
    # This creates a new label field with only the accepted vortices
    la1, nf1 = label(kk[la])

    return la1, nf1

def sijainti_ja_nopeus(xrds, xrpi, pin):
    '''Computes vortex center position and average velocity from labeled field.
    
    For a given vortex label (pin), this function:
    1. Extracts all grid points belonging to that vortex using the label mask
    2. Computes the center-of-mass position (uxk) by averaging spatial coordinates
    3. Computes the bounding box (max/min positions)
    4. Computes the mean velocity (uvk) over all vortex grid points
    
    The function handles non-uniform grids by broadcasting 1D coordinate arrays
    to the full 3D grid using the _bc helper function.
    
    Args:
        xrds: xarray Dataset containing velocity fields (u, v, w) interpolated to 
              cell centers. Must have standard PALM dimensions: (zu_3d, y, x)
        xrpi: xarray DataArray with labeled vortex field (label value indicates vortex ID)
        pin: int, label value identifying the vortex to analyze
    
    Returns:
        uxk: numpy array [x_mean, y_mean, z_mean], center-of-mass position (m)
        uxma: numpy array [x_max, y_max, z_max], maximum position (m)
        uxmi: numpy array [x_min, y_min, z_min], minimum position (m)
        uvk: numpy array [u_mean, v_mean, w_mean], mean velocity (m/s)
    '''
    # Get u velocity field and its dimensions
    u_da = xrds['u']
    dims  = u_da.dims          # Tuple of dimension names: ('zu_3d', 'y', 'x')
    shape = u_da.shape         # Tuple of dimension sizes

    # Create boolean mask for the current vortex (True where label == pin)
    mask = xrpi.squeeze().values == pin  # Shape: (zu_3d, y, x)

    def _bc(arr, dim_name):
        '''Broadcast a 1D array to match the full 3D grid shape.
        
        This helper function takes a 1D coordinate array and broadcasts it
        to the full 3D shape by reshaping to (1,1,n) or similar and using
        numpy's broadcasting rules. The dimension to broadcast is specified
        by dim_name.
        '''
        ax = dims.index(dim_name)   # Get axis index for this dimension
        s = [1] * len(dims)          # Start with [1, 1, 1]
        s[ax] = len(arr)             # Set the size along the target axis
        # Reshape arr to broadcast shape and expand to full shape
        return np.broadcast_to(arr.reshape(s), shape)

    # Extract spatial coordinates for all vortex grid points
    x_sel  = _bc(xrds['x'].values,      'x')[mask]      # x-coordinates in vortex
    y_sel  = _bc(xrds['y'].values,      'y')[mask]      # y-coordinates in vortex
    zu_sel = _bc(xrds['zu_3d'].values, 'zu_3d')[mask]   # z-coordinates in vortex
    
    # Extract velocity components for all vortex grid points
    u_sel  = u_da.values[mask]
    v_sel  = xrds['v'].values[mask]
    w_sel  = xrds['w'].values[mask]

    # Compute center-of-mass position (mean coordinates)
    uxk  = np.array([np.nanmean(x_sel),  np.nanmean(y_sel),  np.nanmean(zu_sel)])
    # Compute bounding box
    uxma = np.array([np.nanmax(x_sel),   np.nanmax(y_sel),   np.nanmax(zu_sel)])
    uxmi = np.array([np.nanmin(x_sel),   np.nanmin(y_sel),   np.nanmin(zu_sel)])
    # Compute mean velocity
    uvk  = np.array([np.nanmean(u_sel),  np.nanmean(v_sel),  np.nanmean(w_sel)])

    return uxk, uxma, uxmi, uvk


def laske_pyörremäärät(QQ, askel=0.1, kynnykset=None):
    '''Computes vortex count as a function of Q-criterion threshold.
    
    This function is commonly used to analyze how vortex count varies with
    the Q-threshold, helping to select an appropriate threshold value for
    vortex identification. It can use either automatic thresholds (from 0
    to max Q with given step size) or provided custom thresholds.
    
    Args:
        QQ: xarray DataArray, Q-criterion field (3D or higher dimensional)
        askel: float, threshold step size when generating automatic thresholds (default: 0.1)
        kynnykset: numpy array, optional pre-computed thresholds (if None, use automatic)
    
    Returns:
        kynnykset: numpy array, Q-threshold values used
        lkm: numpy array, number of vortices detected at each threshold
    '''
    # Generate thresholds automatically if not provided
    if kynnykset is None:
        q_max = float(QQ.max())
        kynnykset = np.arange(0, q_max, askel)
    
    # Initialize count array for each threshold
    lkm = np.zeros(len(kynnykset), dtype=int)
    QQ_np = QQ.values
    
    # For each threshold, count the number of connected components
    for i, qa in enumerate(kynnykset):
        _, n = label(QQ_np > qa)  # n = number of connected regions
        lkm[i] = n
    
    return kynnykset, lkm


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
             (Returns empty arrays if no vortices found after filtering)
    """
    # Label connected regions where Q > Qa (vortices)
    la, nf = label(xr.where(QD > Qa, 1, 0))
    if nf == 0:
        # No vortices found
        return np.array([]), np.array([])

    # Interpolate velocity components to cell centers and compute magnitudes
    # Horizontal velocity magnitude (combining u and v, interpolated to center)
    dsuh = np.sqrt(ds['u'].interp(xu=ds.x)**2 + ds['v'].interp(yv=ds.y)**2)
    # Vertical velocity (interpolated to center z-levels)
    dsuv = ds['w'].interp(zw_3d=ds.zu_3d)

    # Flatten label field and mask out background (label 0)
    labels = la.ravel()
    mask = labels > 0  # Only vortex points (not background)
    labels_m = labels[mask]  # Filtered labels

    # Flatten velocity fields and apply mask
    uh_field = dsuh.data.ravel()
    uv_field = dsuv.data.ravel()
    uh_m = uh_field[mask]  # Horizontal velocities in vortices
    uv_m = uv_field[mask]  # Vertical velocities in vortices

    # Use bincount to efficiently sum velocities by label
    counts = np.bincount(labels_m)         # Number of points per label
    uh_sum = np.bincount(labels_m, weights=uh_m)  # Sum of horizontal velocities
    uv_sum = np.bincount(labels_m, weights=uv_m)  # Sum of vertical velocities

    # Compute mean velocities (skip label 0 which is background)
    uh = uh_sum[1:nf+1] / counts[1:nf+1]
    uv = uv_sum[1:nf+1] / counts[1:nf+1]

    # Filter out vortices smaller than Qk grid points
    if Qk > 1:
        valid = counts[1:nf+1] >= Qk  # Boolean mask for valid-sized vortices
        uh = uh[valid]
        uv = uv[valid]

    return uh, uv


def etsi_alueen_pyörteet(Pn, QD, alue):
    '''Finds all vortices within a specified bounding box.
    
    This function extracts vortex labels that have at least one grid point
    within the specified 3D rectangular region. Useful for analyzing vortices
    in a particular region of interest (e.g., near a building or terrain feature).
    
    Args:
        Pn: numpy array, labeled vortex field (output from harvennus)
        QD: xarray DataArray, Q-criterion field (provides coordinate information)
        alue: tuple (xmin, xmax, ymin, ymax, zmin, zmax), bounding box coordinates
    
    Returns:
        list: Sorted list of vortex labels (integers > 0) found in the region
    '''
    xmin, xmax, ymin, ymax, zmin, zmax = alue

    # Convert label field to xarray for coordinate-based slicing
    Pn_xr = xr.DataArray(Pn, coords=QD.coords, dims=QD.dims)
    # Extract subset within bounding box
    Pn_alue = Pn_xr.sel(
        x=slice(xmin, xmax),
        y=slice(ymin, ymax),
        zu_3d=slice(zmin, zmax)
    ).values

    # Find all unique labels (excluding 0 = background)
    labels = np.unique(Pn_alue)
    return [int(i) for i in labels if i > 0]


def _reuna_suunta(ds_palm, failed_dims, pos):
    '''Generates edge direction code when vortex moves outside domain boundaries.
    
    When backward tracking reaches the domain boundary (cannot find sufficient
    grid points in search region), this function generates a descriptive code
    indicating which edge(s) the vortex crossed. This helps diagnose when and
    where vortices leave the computational domain.
    
    Direction codes:
        L = Left (x < x_mid)     I = Right (x >= x_mid)
        E = East (y < y_mid)     P = West (y >= y_mid)  
        A = Below (z < z_mid)    Y = Above (z >= z_mid)
    
    Args:
        ds_palm: xarray Dataset, original PALM data (provides domain bounds)
        failed_dims: list of dimension names that failed (e.g., ['x', 'zu_3d'])
        pos: numpy array [x_pos, y_pos, z_pos], vortex position at failure point
    
    Returns:
        str: Edge code combining directional letters (e.g., 'LY' = left-upper)
    '''
    # Compute domain center coordinates
    x_mid = (float(ds_palm.x.values[0]) + float(ds_palm.x.values[-1])) / 2
    y_mid = (float(ds_palm.y.values[0]) + float(ds_palm.y.values[-1])) / 2
    z_mid = (float(ds_palm.zu_3d.values[0]) + float(ds_palm.zu_3d.values[-1])) / 2
    
    kirjaimet = []
    # Map each failed dimension to its direction code
    for dim in failed_dims:
        if dim in ('x', 'xu'):
            k = 'L' if pos[0] < x_mid else 'I'  # Left/Right
        elif dim in ('y', 'yv'):
            k = 'E' if pos[1] < y_mid else 'P'  # East/West
        elif dim in ('zu_3d', 'zw_3d'):
            k = 'A' if pos[2] < z_mid else 'Y'  # Ala/Ylä (Below/Above)
        else:
            continue
        # Avoid duplicate letters
        if k not in kirjaimet:
            kirjaimet.append(k)
    
    return ''.join(kirjaimet)


def etsi_edellinen(ds_palm, ds_pyörre, i_pyörre, aika, debug=False, Qa=0.5, Q_koko=100, N_kandidaatit=10, kandidaatit_out=None, painot=(1.0, 1.0, 1.0, 1.0)):
    '''Tracks a vortex backward in time to find its identity in the previous timestep.
    
    This function implements a two-step prediction-and-matching algorithm to solve
    the vortex correspondence problem (finding which vortex in the previous timestep
    corresponds to a given vortex in the current timestep):
    
    STEP 1 - PREDICTION (backward advection):
      - Current vortex position is back-advected by half timestep (dt/2) using
        the current velocity field
      - This gives the predicted position (xk1) where we expect to find the vortex
        in the previous timestep
      - The search region is expanded by the vortex size (xd) to account for growth/shrinkage
    
    STEP 2 - CANDIDATE GENERATION & MATCHING (forward advection):
      - All vortices in the previous timestep are identified using Q-criterion
      - Each candidate vortex is forward-advected by half timestep (dt/2)
      - Candidates are scored based on:
        a) Distance between predicted and advected positions (etäisyys)
        b) Volume similarity (tilavuus) 
        c) Kinetic energy similarity (kineettinen energia)
        d) Vorticity magnitude similarity (pyörteysmagnituudi)
      - The candidate with the lowest score is selected as the match
    
    Args:
        ds_palm: xarray Dataset, original PALM velocity data (staggered grid)
        ds_pyörre: xarray DataArray, labeled vortex field at current timestep
        i_pyörre: int, label of vortex to track
        aika: int, time index of current timestep (to find previous at aika-1)
        debug: bool, if True print detailed matching information
        Qa: float, Q-criterion threshold for vortex identification
        Q_koko: int, minimum vortex size in grid points
        N_kandidaatit: int, number of top candidates to evaluate
        kandidaatit_out: list, optional output list to collect candidate details
        painot: tuple, weights for (distance, volume, energy, vorticity) scoring
    
    Returns:
        xarray DataArray: Labeled vortex field at previous timestep (with current vortex label)
        string: If vortex left domain, returns edge direction code (e.g., 'LY')
        None: If no suitable candidate found
    '''
    
    # ========================================================================
    # STEP 1: PREDICTION - Back-advect current vortex to previous timestep
    # ========================================================================
    
    # Calculate time step duration
    dt = ds_palm.time.isel(time=aika).data - ds_palm.time.isel(time=(aika-1)).data

    # Find bounding box of current vortex
    mask  = ds_pyörre.squeeze() == i_pyörre
    x_min = float(ds_pyörre.x.where(mask.any(('y', 'zu_3d'))).min(skipna=True))
    x_max = float(ds_pyörre.x.where(mask.any(('y', 'zu_3d'))).max(skipna=True))
    y_min = float(ds_pyörre.y.where(mask.any(('x', 'zu_3d'))).min(skipna=True))
    y_max = float(ds_pyörre.y.where(mask.any(('x', 'zu_3d'))).max(skipna=True))
    z_min = float(ds_pyörre.zu_3d.where(mask.any(('x', 'y'))).min(skipna=True))
    z_max = float(ds_pyörre.zu_3d.where(mask.any(('x', 'y'))).max(skipna=True))
    
    # Extract current timestep data in region around vortex
    ds_sub_stag = ds_palm.isel(time=aika).sel(
        x=slice(x_min, x_max), xu=slice(x_min, x_max),
        y=slice(y_min, y_max), yv=slice(y_min, y_max),
        zu_3d=slice(z_min, z_max), zw_3d=slice(z_min, z_max)
    ).compute()
    
    # Check if bounding box has enough points in each dimension
    failed = [d for d in ('x', 'xu', 'y', 'yv', 'zu_3d', 'zw_3d') if ds_sub_stag.sizes.get(d, 0) < 2]
    if failed:
        # Vortex is at domain boundary
        pos = np.array([(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2])
        return _reuna_suunta(ds_palm, failed, pos)
    
    # Interpolate staggered velocity components to cell centers
    dsi_sub = xr.Dataset({v: ds_sub_stag[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}).interp(
        xu=xr.DataArray(ds_sub_stag.x.values, dims='x'),
        yv=xr.DataArray(ds_sub_stag.y.values, dims='y'),
        zw_3d=xr.DataArray(ds_sub_stag.zu_3d.values, dims='zu_3d')
    )
    
    # Extract vortex field at current timestep
    ds_pyörre_sub = ds_pyörre.squeeze().sel(
        x=slice(x_min, x_max), y=slice(y_min, y_max), zu_3d=slice(z_min, z_max)
    )
    
    # Compute center position and velocity of current vortex
    xk0, xma0, xmi0, vk0 = sijainti_ja_nopeus(dsi_sub, ds_pyörre_sub, i_pyörre)
    
    # Back-advect by half timestep to get predicted position at previous timestep
    # xk1 = predicted center, xma1/xmi1 = predicted bounding box
    xk1 = xk0 - 0.5*vk0*dt
    xma1 = xma0 - 0.5*vk0*dt
    xmi1 = xmi0 - 0.5*vk0*dt

    # Store reference vortex properties for candidate matching
    # These will be used to score candidates based on property similarity
    _x_ref  = ds_sub_stag.coords['x'].values
    _y_ref  = ds_sub_stag.coords['y'].values
    _zu_ref = ds_sub_stag.coords['zu_3d'].values
    _konteksti_ref = {
        'maski':    (ds_pyörre_sub.values == i_pyörre).astype(bool),
        'dx':       float(_x_ref[1] - _x_ref[0]) if len(_x_ref) > 1 else 1.0,
        'dy':       float(_y_ref[1] - _y_ref[0]) if len(_y_ref) > 1 else 1.0,
        'x': _x_ref, 'y': _y_ref, 'zu': _zu_ref,
        'u_cc':     dsi_sub['u'].values,
        'v_cc':     dsi_sub['v'].values,
        'w_cc':     dsi_sub['w'].values,
        'ds_stagn': xr.Dataset({v: ds_sub_stag[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}),
    }
    _omn_ref     = laske_pyörteen_ominaisuudet(_konteksti_ref)
    tilavuus_ref = _omn_ref.get('tilavuus',            float('nan'))
    pituus_ref   = _omn_ref.get('pituus',              float('nan'))
    ke_ref       = _omn_ref.get('kineettinen_energia',  float('nan'))
    vort_ref     = _omn_ref.get('pyörteysmagnituudi',   float('nan'))
    del _x_ref, _y_ref, _zu_ref, _konteksti_ref, _omn_ref

    # Vortex size (used for search region expansion)
    xd = xma1 - xmi1

    # Free memory of temporary variables
    del xk0, xma0, xmi0, vk0

    # ========================================================================
    # STEP 2: CANDIDATE SEARCH & MATCHING - Find best matching vortex
    # ========================================================================
    
    # Expand search region around predicted vortex position by one vortex size
    # This accounts for vortex growth/shrinkage and provides safety margin
    ds_alue = ds_palm.isel(time=(aika-1)).sel(
        x=slice(xmi1[0]-xd[0],xma1[0]+xd[0]),xu=slice(xmi1[0]-xd[0],xma1[0]+xd[0]),
        y=slice(xmi1[1]-xd[1],xma1[1]+xd[1]),yv=slice(xmi1[1]-xd[1],xma1[1]+xd[1]),
        zu_3d=slice(xmi1[2]-xd[2],xma1[2]+xd[2]),zw_3d=slice(xmi1[2]-xd[2],xma1[2]+xd[2])
    ).compute()
    
    # Check that search region has sufficient points
    failed = [d for d in ('x', 'xu', 'y', 'yv', 'zu_3d', 'zw_3d') if ds_alue.sizes.get(d, 0) < 2]
    if failed:
        return _reuna_suunta(ds_palm, failed, xk1)
    
    # Identify vortices in the expanded search region using Q-criterion
    QD = Q(ds_alue).drop_vars(['xu','yv','zw_3d'])
    Pnk, _ = label(xr.where(QD>Qa,1,0))  # Label connected components
    Pn, Pl = harvennus(Pnk, max(1,int(Q_koko)))  # Filter by size
    
    # Create xarray DataArray for vortex field
    ds_pyörre2 = xr.DataArray(Pn,coords=QD.coords,dims=QD.dims).rename('pyörre').expand_dims('time')
    
    # Interpolate velocity components to cell centers for property calculations
    ds_interpoloitup = xr.Dataset({v: ds_alue[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}).interp(
        xu=xr.DataArray(ds_alue.x.values, dims='x'),
        yv=xr.DataArray(ds_alue.y.values, dims='y'),
        zw_3d=xr.DataArray(ds_alue.zu_3d.values, dims='zu_3d')
    )
    
    # Extract grid information
    x_vals    = QD.coords['x'].values
    y_vals    = QD.coords['y'].values
    zu_vals   = QD.coords['zu_3d'].values
    dx_k      = float(x_vals[1] - x_vals[0])  if len(x_vals)  > 1 else 1.0
    dy_k      = float(y_vals[1] - y_vals[0])  if len(y_vals)  > 1 else 1.0
    ds_stagn_k = xr.Dataset({v: ds_alue[v].reset_coords(drop=True) for v in ['u', 'v', 'w']})
    u_cc      = ds_interpoloitup['u'].values
    v_cc      = ds_interpoloitup['v'].values
    w_cc      = ds_interpoloitup['w'].values
    pn_sq     = ds_pyörre2.squeeze().values
    
    # Candidate distance calculation:
    # For each vortex in previous timestep, forward-advect it by dt/2
    # to get the expected position at current timestep (xk2).
    # Distance = ||xk1 - xk2|| where xk1 is back-advected current position
    kandidaatit = []
    for i in range(1, Pl + 1):
        xk0, xma0, xmi0, vk0 = sijainti_ja_nopeus(ds_interpoloitup, ds_pyörre2, i)
        # Forward-advect previous vortex by half timestep
        xk2 = xk0 + 0.5*vk0*dt
        # Compute distance between predicted (xk1) and advected (xk2) positions
        et = np.linalg.norm(xk1-xk2)
        if debug:
            print(f'Pyörre {i}: sijainti {xk2}, etäisyys odotettuun {et}')
        kandidaatit.append((et, i))

    # Sort candidates by distance (ascending order - closest first)
    kandidaatit.sort(key=lambda x: x[0])
    # Keep only top N_kandidaatit closest candidates for detailed evaluation
    lahimmat = kandidaatit[:N_kandidaatit]

    if lahimmat:
        # ================================================================
        # CANDIDATE SCORING AND SELECTION
        # ================================================================
        
        # Calculate geometric and physical properties for each top candidate
        kand_omn = []
        for _, ik in lahimmat:
            konteksti_k = {
                'maski':    (pn_sq == ik).astype(bool),
                'dx': dx_k, 'dy': dy_k,
                'x': x_vals, 'y': y_vals, 'zu': zu_vals,
                'u_cc': u_cc, 'v_cc': v_cc, 'w_cc': w_cc,
                'ds_stagn': ds_stagn_k,
            }
            kand_omn.append(laske_pyörteen_ominaisuudet(konteksti_k))

        def _suhde(val, ref):
            '''Computes relative deviation: |val - ref| / |ref|.
            
            Returns NaN if reference is zero or NaN (undefined relative deviation).
            This is used to score property similarity between candidates and reference.
            '''
            if np.isfinite(ref) and ref != 0.0:
                return abs(val - ref) / abs(ref)
            return float('nan')

        # SCORING SCHEME:
        # Total score = weighted sum of normalized deviations
        # Lower score = better match
        # Components:
        #   s_et   = normalized distance: (et / vortex_length)
        #   s_vol  = relative volume change: |vol_candidate - vol_ref| / vol_ref
        #   s_ke   = relative kinetic energy change
        #   s_vort = relative vorticity magnitude change
        w_et, w_vol, w_ke, w_vort = painot  # Weighting coefficients
        pisteet = []
        for (et, ik), omn_k in zip(lahimmat, kand_omn):
            # Normalize distance by reference vortex length
            s_et   = (et / pituus_ref) if (np.isfinite(pituus_ref) and pituus_ref != 0.0) else float('nan')
            # Compute relative property deviations
            s_vol  = _suhde(omn_k.get('tilavuus',            float('nan')), tilavuus_ref)
            s_ke   = _suhde(omn_k.get('kineettinen_energia', float('nan')), ke_ref)
            s_vort = _suhde(omn_k.get('pyörteysmagnituudi',  float('nan')), vort_ref)
            # Combine scores: include only finite terms in weighted sum
            osat   = [w * t for w, t in zip((w_et, w_vol, w_ke, w_vort), (s_et, s_vol, s_ke, s_vort)) if np.isfinite(t)]
            pisteet.append(sum(osat))
            if debug:
                print(
                    f'Pyörre {ik}: pisteet {sum(osat):.3f} '
                    f'(et={s_et:.3f}, vol={s_vol:.3f}, ke={s_ke:.3f}, vort={s_vort:.3f})'
                )

        # Select candidate with lowest (best) score
        paras_k  = int(np.argmin(pisteet))
        _, i_pyörre2 = lahimmat[paras_k]

        if debug and len(lahimmat) > 1:
            paras_pisteet = pisteet[paras_k]
            # Print relative scores of other candidates compared to best
            suhteelliset  = [f'{p/paras_pisteet:.2f}' for j, p in enumerate(pisteet) if j != paras_k]
            print(f'Pyörre {i_pyörre}: {len(lahimmat)-1} muun lähimmän kandidaatin suhteelliset pisteet: {", ".join(suhteelliset)}')

        # Optional: save candidate details for debugging
        if debug and kandidaatit_out is not None:
            aika_arvo = float(ds_palm.time.isel(time=aika-1).data)
            kand_step = []
            for omn_k, (_, ik) in zip(kand_omn, lahimmat):
                omn_k['aika'] = aika_arvo
                kand_step.append(omn_k)
            kandidaatit_out.append(kand_step)

        # Create output: re-label vortex field with current vortex label
        # This maintains label continuity through time
        Pn[Pn!=i_pyörre2] = 0  # Set all other vortices to 0 (background)
        Pn[Pn==i_pyörre2] = i_pyörre  # Relabel matched vortex with current label
        ds_pyörre3 = xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).rename('pyörre').expand_dims('time')
        if debug:
            print(f'Valittu pyörre {i_pyörre2}')

        # Return vortex field with matched vortex at previous timestep
        return ds_pyörre3

    else:
        # No candidates found (search region is empty or no vortices identified)
        # Tracking stops
        return None


# ---------------------------------------------------------------------------
# Ominaisuusrekisteri
# ---------------------------------------------------------------------------

class Ominaisuus(NamedTuple):
    avain:         str              # result dict key, e.g. 'tilavuus'
    funktio:       Callable         # (konteksti: dict) -> float; None for post-hoc quantities
    teema:         str              # theme for output file grouping, e.g. 'geometria'
    otsikko:       str              # plot title and y-axis label
    yksikkö:       str              # y-axis unit
    subplot_avain: str  = None      # if set, quantities with the same key share one subplot
    label:         str  = None      # legend label when multiple lines share a subplot
    linestyle:     str  = '-'       # matplotlib linestyle, e.g. '--' for predicted
    vari:          str  = None      # matplotlib color; None = auto-cycle per subplot


# ---------------------------------------------------------------------------
# Per-quantity functions
#
# Each function takes a single context dict (konteksti) and returns a float
# (or nan if the quantity cannot be computed). The docstring lists which
# context keys the function reads.
#
# Current context keys:
#   'maski'  – bool numpy array (nz, ny, nx), True = vortex grid point
#   'dx'     – float, x grid spacing (m)
#   'dy'     – float, y grid spacing (m)
#   'x'      – 1-D numpy array, x cell-centre coordinates (m)
#   'y'      – 1-D numpy array, y cell-centre coordinates (m)
#   'zu'     – 1-D numpy array, z-coordinates (m, may be non-uniform)
#   'u_cc'     – numpy array (nz, ny, nx), u interpolated to cell centres (m/s)
#   'v_cc'     – numpy array (nz, ny, nx), v interpolated to cell centres (m/s)
#   'w_cc'     – numpy array (nz, ny, nx), w interpolated to cell centres (m/s)
#   'ds_stagn' – xr.Dataset with u, v, w on their native staggered grids
# ---------------------------------------------------------------------------

def laske_tilavuus(konteksti: dict) -> float:
    '''Calculates vortex volume by summing voxel volumes.
    
    This function computes the total volume occupied by the vortex by counting
    all grid points that belong to the vortex (maski=True) and multiplying by
    the cell volume. Grid spacing can be non-uniform in the vertical direction.
    
    Algorithm:
      1. For each horizontal layer (z-level), count grid points in vortex
      2. Compute vertical spacing (dz) for each layer
      3. Sum: volume = dx * dy * sum(counts_per_layer * dz_per_layer)
    
    Uses: 'maski' (bool mask), 'dx' (float), 'dy' (float), 'zu' (1D array)
    
    Returns:
        float: Vortex volume in m³
    '''
    maski = konteksti['maski']
    dx    = konteksti['dx']
    dy    = konteksti['dy']
    zu    = konteksti['zu']

    # Compute vertical grid spacing (dz) between levels
    # For the last level, use the spacing of the previous interval
    diffs = np.diff(zu)
    dz_full = np.append(diffs, diffs[-1])
    
    # Count grid points in vortex at each height level
    counts_per_layer = np.sum(maski, axis=(1, 2)).astype(float)
    
    # Volume = horizontal cell area × vertical spacing × count per level
    return float(dx * dy * np.dot(counts_per_layer, dz_full))


def _valmistele_luuranko(konteksti: dict) -> None:
    '''Prepares skeleton and distance transform data for length/thickness calculations.
    
    This function computes and caches skeleton and distance-transform data for a vortex.
    Called once per vortex per timestep by laske_pyörteen_ominaisuudet before evaluating
    skeleton-based properties (length, thickness, curvature).
    
    Algorithm:
      1. Extract vortex bounding box and crop to minimal size
      2. Resample mask to uniform vertical grid spacing (required for skeletonization)
      3. Compute 3D skeleton using morphological thinning
      4. Compute 3D Euclidean distance transform
      5. Order skeleton points along the vortex centerline (path-finding)
    
    Output stored in konteksti['_luuranko']:
        None  — if vortex has < 3 grid points
        dict  — keys: 'maski_uniform' (resampled mask), 'dz_med' (median spacing),
                'skel' (3D skeleton), 'edt' (distance transform),
                'ordered_pts' (skeleton points ordered along centerline, or None if < 2 points)
    
    Uses: 'maski', 'dx', 'dy', 'zu'
    
    Note: Requires scikit-image library (skimage.morphology.skeletonize)
    '''
    from scipy.ndimage import distance_transform_edt, convolve
    try:
        from skimage.morphology import skeletonize
    except ImportError:
        raise ImportError(
            'scikit-image puuttuu. Asenna se komennolla: sudo apt install python3-skimage'
        )

    maski = konteksti['maski']
    dx    = konteksti['dx']
    dy    = konteksti['dy']
    zu    = konteksti['zu']

    # Check if vortex has sufficient grid points for skeleton computation
    if maski.sum() < 3:
        konteksti['_luuranko'] = None
        return

    # Find indices of vortex grid points
    z_idx_arr, y_idx_arr, x_idx_arr = np.where(maski)
    z0, z1 = int(z_idx_arr.min()), int(z_idx_arr.max()) + 1
    y0, y1 = int(y_idx_arr.min()), int(y_idx_arr.max()) + 1
    x0, x1 = int(x_idx_arr.min()), int(x_idx_arr.max()) + 1
    
    # Crop mask and z-coordinates to vortex bounding box
    maski_crop = maski[z0:z1, y0:y1, x0:x1]
    zu_crop    = zu[z0:z1]

    # Compute median vertical grid spacing for resampling
    dz_med = float(np.median(np.diff(zu)))
    # Create uniform vertical grid within cropped region
    z_uniform = np.arange(zu_crop[0], zu_crop[-1] + dz_med * 0.5, dz_med) if len(zu_crop) > 1 else zu_crop.copy()
    # Find nearest grid indices in original (non-uniform) z-grid
    z_idx = np.clip(np.searchsorted(zu_crop, z_uniform, side='left'), 0, maski_crop.shape[0] - 1)
    # Resample mask to uniform z-spacing (required for skeletonization)
    maski_uniform = maski_crop[z_idx, :, :]

    # Compute 3D skeleton (morphological centerline)
    skel = skeletonize(maski_uniform).astype(bool)
    skel_pts = np.argwhere(skel)  # Get (z, y, x) indices of skeleton points
    
    # Compute 3D Euclidean distance transform from skeleton to boundary
    # sampling parameter accounts for non-unit grid spacing
    edt = distance_transform_edt(maski_uniform, sampling=(dz_med, dy, dx))

    # Check if skeleton has sufficient points for path-finding
    if skel_pts.shape[0] < 2:
        konteksti['_luuranko'] = {
            'maski_uniform': maski_uniform, 'dz_med': dz_med,
            'skel': skel, 'edt': edt, 'ordered_pts': None,
        }
        return

    # ====== Order skeleton points along centerline (greedy nearest-neighbor) ======
    # Convert skeleton indices to physical coordinates
    pts_phys = skel_pts * np.array([dz_med, dy, dx], dtype=float)
    
    # Determine skeleton topology: find endpoints (nodes with ≤ 2 neighbors)
    # This is used as starting point for path-following
    kern = np.ones((3, 3, 3), dtype=np.uint8)
    naap_lkm = convolve(skel.astype(np.uint8), kern, mode='constant', cval=0)
    endpoints = np.where(naap_lkm[skel] <= 2)[0]
    start_idx = int(endpoints[0]) if len(endpoints) > 0 else 0

    # Greedy nearest-neighbor path following through skeleton points
    N = len(pts_phys)
    visited = np.zeros(N, dtype=bool)
    order = []
    cur = start_idx
    while len(order) < N:
        order.append(cur)
        visited[cur] = True
        # Find nearest unvisited point
        dists = np.linalg.norm(pts_phys - pts_phys[cur], axis=1)
        dists[visited] = np.inf  # Mark visited points as unreachable
        nxt = int(np.argmin(dists))
        if dists[nxt] == np.inf:  # All remaining points are visited or unreachable
            break
        cur = nxt

    # Store skeleton data in context for later use by length/thickness functions
    konteksti['_luuranko'] = {
        'maski_uniform': maski_uniform, 'dz_med': dz_med,
        'skel': skel, 'edt': edt, 'ordered_pts': pts_phys[order],
    }


def laske_pituus(konteksti: dict) -> float:
    '''Computes vortex centerline length using skeleton-based path.
    
    The skeleton (morphological thinning) gives a 1-voxel-thick centerline.
    Skeleton points are ordered along a path from one endpoint to the other.
    Length is computed as the sum of distances between consecutive skeleton points.
    
    Uses: 'maski', 'dx', 'dy', 'zu' (or pre-computed '_luuranko' cache)
    
    Returns:
        float: Centerline length (m). Returns NaN if skeleton has < 2 points.
    '''
    # Compute and cache skeleton if not already done
    if '_luuranko' not in konteksti:
        _valmistele_luuranko(konteksti)
    lr = konteksti['_luuranko']
    if lr is None:
        return float('nan')
    
    ordered_pts = lr['ordered_pts']  # Skeleton points ordered along centerline
    if ordered_pts is None or len(ordered_pts) < 2:
        return float('nan')
    
    # Sum distances between consecutive skeleton points
    return float(np.sum(np.linalg.norm(np.diff(ordered_pts, axis=0), axis=1)))


def laske_paksuus(konteksti: dict) -> float:
    '''Computes mean vortex thickness (local radius) using distance transform.
    
    The distance transform (EDT) gives the distance from each vortex point to
    the nearest boundary. The thickness is defined as twice the mean distance
    along the skeleton: thickness = 2 × mean(EDT at skeleton points).
    
    This gives a robust estimate of the local vortex radius independent of
    specific geometry, useful for tracking and comparison.
    
    Uses: 'maski', 'dx', 'dy', 'zu' (or pre-computed '_luuranko' cache)
    
    Returns:
        float: Mean vortex thickness (m). Returns NaN if skeleton is empty.
    '''
    # Compute and cache skeleton if not already done
    if '_luuranko' not in konteksti:
        _valmistele_luuranko(konteksti)
    lr = konteksti['_luuranko']
    if lr is None:
        return float('nan')
    
    # Extract distance transform values at skeleton points
    skel_edt = lr['edt'][lr['skel']]
    # Thickness = 2 × mean distance to boundary
    return float(2.0 * np.mean(skel_edt)) if skel_edt.size > 0 else float('nan')


def laske_kaarevuus(konteksti: dict) -> float:
    '''Computes mean Menger curvature along skeleton centerline.
    
    Menger curvature measures how much a curve deviates from being straight,
    computed at each skeleton point using three consecutive points.
    For three points A, B, C, curvature = 4 * area(ABC) / (|AB| * |BC| * |CA|).
    
    The mean curvature provides a scalar measure of vortex winding/tortuosity:
    - Curvature ≈ 0: straight vortex filament
    - Curvature > 0: bent or spiral vortex
    
    Uses: 'maski', 'dx', 'dy', 'zu' (or pre-computed '_luuranko' cache)
    
    Returns:
        float: Mean Menger curvature (1/m). Returns NaN if skeleton has < 3 points.
    '''
    # Compute and cache skeleton if not already done
    if '_luuranko' not in konteksti:
        _valmistele_luuranko(konteksti)
    lr = konteksti['_luuranko']
    if lr is None:
        return float('nan')
    
    ordered_pts = lr['ordered_pts']
    if ordered_pts is None or len(ordered_pts) < 3:
        return float('nan')

    nan = float('nan')
    kappas = []
    
    # Compute Menger curvature at each interior skeleton point
    for i in range(1, len(ordered_pts) - 1):
        A = ordered_pts[i - 1]
        B = ordered_pts[i]
        C = ordered_pts[i + 1]
        
        # Edge lengths of triangle ABC
        a = np.linalg.norm(C - B)  # |BC|
        b = np.linalg.norm(B - A)  # |AB|
        c = np.linalg.norm(C - A)  # |AC|
        denom = a * b * c
        
        if denom > 0:
            # Area of triangle using cross product: Area = 0.5 * ||AC × AB||
            area = 0.5 * np.linalg.norm(np.cross(C - A, B - A))
            # Menger curvature = 4 * Area / (product of side lengths)
            kappas.append(4.0 * area / denom)
    
    return float(np.mean(kappas)) if kappas else nan


# ---------------------------------------------------------------------------
# Centroid helpers (not in registry — used internally for realised velocity)
# ---------------------------------------------------------------------------

def laske_kesk_x(konteksti: dict) -> float:
    '''Pyörteen massakeskipisteen x-koordinaatti.

    Käyttää: 'maski', 'x'
    '''
    maski = konteksti['maski']
    x     = konteksti['x']
    if not maski.any():
        return float('nan')
    _, _, x_idx = np.where(maski)
    return float(np.mean(x[x_idx]))


def laske_kesk_y(konteksti: dict) -> float:
    '''Pyörteen massakeskipisteen y-koordinaatti.

    Käyttää: 'maski', 'y'
    '''
    maski = konteksti['maski']
    y     = konteksti['y']
    if not maski.any():
        return float('nan')
    _, y_idx, _ = np.where(maski)
    return float(np.mean(y[y_idx]))


def laske_kesk_z(konteksti: dict) -> float:
    '''Pyörteen massakeskipisteen z-koordinaatti.

    Käyttää: 'maski', 'zu'
    '''
    maski = konteksti['maski']
    zu    = konteksti['zu']
    if not maski.any():
        return float('nan')
    z_idx, _, _ = np.where(maski)
    return float(np.mean(zu[z_idx]))


# ---------------------------------------------------------------------------
# Velocity functions
# ---------------------------------------------------------------------------

def laske_nopeus_enn_u(konteksti: dict) -> float:
    '''Pyörteen ennustettu u-nopeus: keskiarvo pyörresolujen yli.

    Käyttää: 'maski', 'u_cc'
    '''
    maski = konteksti['maski']
    u_cc  = konteksti['u_cc']
    if not maski.any():
        return float('nan')
    return float(np.nanmean(u_cc[maski]))


def laske_nopeus_enn_v(konteksti: dict) -> float:
    '''Pyörteen ennustettu v-nopeus: keskiarvo pyörresolujen yli.

    Käyttää: 'maski', 'v_cc'
    '''
    maski = konteksti['maski']
    v_cc  = konteksti['v_cc']
    if not maski.any():
        return float('nan')
    return float(np.nanmean(v_cc[maski]))


def laske_nopeus_enn_w(konteksti: dict) -> float:
    '''Pyörteen ennustettu w-nopeus: keskiarvo pyörresolujen yli.

    Käyttää: 'maski', 'w_cc'
    '''
    maski = konteksti['maski']
    w_cc  = konteksti['w_cc']
    if not maski.any():
        return float('nan')
    return float(np.nanmean(w_cc[maski]))


def laske_pyörteysmagnituudi(konteksti: dict) -> float:
    '''Pyörteisyysmagnituudin summa pyörresolujen yli.

    |ω| = √(ω₁² + ω₂² + ω₃²), missä ω = ∇×u lasketaan hilaavaisilla kentillä.

    Käyttää: 'maski', 'ds_stagn'
    '''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    omega = vorticity(konteksti['ds_stagn'])
    mag = np.sqrt(omega['omega_1'].values**2
                  + omega['omega_2'].values**2
                  + omega['omega_3'].values**2)
    return float(np.nansum(mag[maski]))


def laske_helisiteetti(konteksti: dict) -> float:
    '''Helisiteetin summa pyörresolujen yli: H = u·ω = u·ω₁ + v·ω₂ + w·ω₃.

    Nopeus käytetään interpoloituna solukeskipisteisiin; pyörteisyys lasketaan
    hilaavaisilla kentillä.

    Käyttää: 'maski', 'u_cc', 'v_cc', 'w_cc', 'ds_stagn'
    '''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    omega = vorticity(konteksti['ds_stagn'])
    hel = (konteksti['u_cc'] * omega['omega_1'].values
           + konteksti['v_cc'] * omega['omega_2'].values
           + konteksti['w_cc'] * omega['omega_3'].values)
    return float(np.nansum(hel[maski]))


def laske_kineettinen_energia(konteksti: dict) -> float:
    '''Pyörteen kineettinen energia: summa 0.5*(u²+v²+w²) pyörresolujen yli.

    Käyttää: 'maski', 'u_cc', 'v_cc', 'w_cc'
    '''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    u_cc = konteksti['u_cc']
    v_cc = konteksti['v_cc']
    w_cc = konteksti['w_cc']
    return float(np.nansum(0.5 * (u_cc[maski]**2 + v_cc[maski]**2 + w_cc[maski]**2)))


# ---------------------------------------------------------------------------
# Registry — add new quantities here
# ---------------------------------------------------------------------------

OMINAISUUDET: list = [
    # Geometry
    Ominaisuus('tilavuus',  laske_tilavuus,  'geometria', 'Tilavuus',              'm³'),
    Ominaisuus('pituus',    laske_pituus,    'geometria', 'Kokonaispituus',         'm'),
    Ominaisuus('paksuus',   laske_paksuus,   'geometria', 'Keskimääräinen paksuus', 'm'),
    Ominaisuus('kaarevuus', laske_kaarevuus, 'geometria', 'Kaarevuus',              'm⁻¹'),
    # Velocity — predicted (mean over vortex cells, dashed) and realised (centroid displacement / dt, solid)
    # All six share one subplot; linestyle distinguishes type, label distinguishes component.
    Ominaisuus('nopeus_enn_u', laske_nopeus_enn_u, 'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'u (enn.)', '--', 'C0'),
    Ominaisuus('nopeus_enn_v', laske_nopeus_enn_v, 'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'v (enn.)', '--', 'C1'),
    Ominaisuus('nopeus_enn_w', laske_nopeus_enn_w, 'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'w (enn.)', '--', 'C2'),
    Ominaisuus('nopeus_tot_u', None,               'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'u (tot.)', '-',  'C0'),
    Ominaisuus('nopeus_tot_v', None,               'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'v (tot.)', '-',  'C1'),
    Ominaisuus('nopeus_tot_w', None,               'dynamiikka', 'Nopeus', 'm s⁻¹', 'dynamiikka', 'w (tot.)', '-',  'C2'),
    # Kinetic energy and vorticity
    Ominaisuus('kineettinen_energia', laske_kineettinen_energia,  'dynamiikka', 'Kineettinen energia',     'm² s⁻²'),
    Ominaisuus('pyörteysmagnituudi',  laske_pyörteysmagnituudi,   'dynamiikka', 'Pyörteisyysmagnituudi',   's⁻¹'),
    Ominaisuus('helisiteetti',        laske_helisiteetti,         'dynamiikka', 'Helisiteetti',            'm s⁻²'),
]


# ---------------------------------------------------------------------------
# Wrapper and plotting
# ---------------------------------------------------------------------------

def laske_apu_ominaisuudet(konteksti: dict) -> dict:
    '''Laskee johdettujen ominaisuuksien vaatimat apusuureet (ei rekisterissä).

    Returns:
        dict avaimilla '_kesk_x', '_kesk_y', '_kesk_z'
    '''
    return {
        '_kesk_x': laske_kesk_x(konteksti),
        '_kesk_y': laske_kesk_y(konteksti),
        '_kesk_z': laske_kesk_z(konteksti),
    }


def laske_pyörteen_ominaisuudet(konteksti: dict) -> dict:
    '''Laskee kaikki rekisteröidyt pyörteen ominaisuudet yhdellä aika-askeleella.

    Rekisterin merkinnät, joilla funktio=None, jätetään välistä — niiden arvot
    täydennetään myöhemmin laske_johdetut_ominaisuudet-kutsulla.

    Args:
        konteksti: dict, sisältää laskennan tarvitsemat tiedot

    Returns:
        dict, avaimet OMINAISUUDET-rekisterin mukaan (ei None-funktion avaimia)
        + apuavaimet '_kesk_x', '_kesk_y', '_kesk_z'
    '''
    _valmistele_luuranko(konteksti)  # compute once; laske_pituus/paksuus/kaarevuus reuse it
    omn = {o.avain: o.funktio(konteksti) for o in OMINAISUUDET if o.funktio is not None}
    omn.update(laske_apu_ominaisuudet(konteksti))
    return omn


def laske_johdetut_ominaisuudet(ominaisuus_lista: list) -> None:
    '''Laskee johdetut ominaisuudet (toteutunut nopeus) ominaisuus_listaan.

    Kutsutaan sen jälkeen, kun kaikki aika-askelet on laskettu ja lista
    järjestetty ajan mukaan. Muokkaa listaa paikan päällä.

    Toteutunut nopeus lasketaan massakeskipisteen siirtymästä peräkkäisten
    aika-askelten välillä (keskeisdifferenssi sisäpisteissä, yksisuuntainen
    differenssi päätepisteissä).

    Käyttää avaimia: '_kesk_x', '_kesk_y', '_kesk_z', 'aika'
    Lisää avaimet:   'nopeus_tot_u', 'nopeus_tot_v', 'nopeus_tot_w'
    '''
    nan = float('nan')
    n = len(ominaisuus_lista)

    for i, d in enumerate(ominaisuus_lista):
        if n < 2:
            d['nopeus_tot_u'] = nan
            d['nopeus_tot_v'] = nan
            d['nopeus_tot_w'] = nan
            continue

        if i == 0:
            prev, nxt = ominaisuus_lista[0], ominaisuus_lista[1]
        elif i == n - 1:
            prev, nxt = ominaisuus_lista[n - 2], ominaisuus_lista[n - 1]
        else:
            prev, nxt = ominaisuus_lista[i - 1], ominaisuus_lista[i + 1]

        dt = nxt['aika'] - prev['aika']
        if dt == 0:
            d['nopeus_tot_u'] = nan
            d['nopeus_tot_v'] = nan
            d['nopeus_tot_w'] = nan
        else:
            d['nopeus_tot_u'] = (nxt['_kesk_x'] - prev['_kesk_x']) / dt
            d['nopeus_tot_v'] = (nxt['_kesk_y'] - prev['_kesk_y']) / dt
            d['nopeus_tot_w'] = (nxt['_kesk_z'] - prev['_kesk_z']) / dt


def piirra_ominaisuudet(ominaisuus_lista: list, kuvatiedostopohja: str,
                        kandidaatit_lista: list = None) -> None:
    '''Piirtää pyörteen ominaisuudet ajan funktiona, yksi PNG-tiedosto per teema.

    Useampi rekisterimerkintä voi jakaa saman kuvaajan asettamalla saman
    subplot_avain-arvon — tällöin kaikki merkinnät piirretään samaan akseliin
    ja selite näytetään automaattisesti.

    Args:
        ominaisuus_lista: list of dicts with keys 'aika' + OMINAISUUDET avaimet,
                          järjestettynä ajan mukaan
        kuvatiedostopohja: str, tiedostopohja ilman päätettä,
                           esim. 'tulokset/pyörre_ominaisuudet'
                           → 'tulokset/pyörre_ominaisuudet_geometria.png'
        kandidaatit_lista: optional list of lists of dicts (one inner list per
                           timestep, each dict a candidate vortex's properties);
                           plotted as 'x' markers without connecting lines.
    '''
    import matplotlib.pyplot as plt

    teemat: dict = {}
    for omn in OMINAISUUDET:
        teemat.setdefault(omn.teema, []).append(omn)

    ajat = [d['aika'] for d in ominaisuus_lista]
    for teema, lista in teemat.items():
        # Group quantities that share a subplot
        subplot_grupit: dict = {}  # group key → [Ominaisuus, ...]
        for omn in lista:
            gkey = omn.subplot_avain if omn.subplot_avain is not None else omn.avain
            subplot_grupit.setdefault(gkey, []).append(omn)

        n     = len(subplot_grupit)
        ncols = 2
        nrows = (n + 1) // 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
        axes_flat = np.array(axes).flatten()

        kand_flat = [d for step in kandidaatit_lista for d in step] if kandidaatit_lista else []
        for ax, (_, grp) in zip(axes_flat, subplot_grupit.items()):
            for omn in grp:
                arvot = [d.get(omn.avain, float('nan')) for d in ominaisuus_lista]
                ax.plot(ajat, arvot, label=omn.label, linestyle=omn.linestyle,
                        color=omn.vari)
                if kand_flat and omn.funktio is not None:
                    kand_ajat  = [d['aika'] for d in kand_flat]
                    kand_arvot = [d.get(omn.avain, float('nan')) for d in kand_flat]
                    ax.plot(kand_ajat, kand_arvot, 'x', color=omn.vari, zorder=3)
            ax.set_xlabel('Aika (s)')
            ax.set_ylabel(f'{grp[0].otsikko} ({grp[0].yksikkö})')
            ax.set_title(grp[0].otsikko)
            if any(o.label is not None for o in grp):
                ax.legend()

        for ax in axes_flat[n:]:
            ax.set_visible(False)
        fig.tight_layout()
        tiedosto = f'{kuvatiedostopohja}_{teema}.png'
        fig.savefig(tiedosto, dpi=150)
        plt.close(fig)
        print(f'Ominaisuuskuva tallennettu: {tiedosto}')

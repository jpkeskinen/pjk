#!/usr/bin/env python3
"""Vortex geometric and physical properties.

This module provides:
- Ominaisuus registry entry (NamedTuple describing one property)
- Per-quantity computation functions (laske_* prefix)
- OMINAISUUDET registry (ordered list of all tracked properties)
- Batch computation wrapper laske_pyörteen_ominaisuudet
- Post-hoc centroid-velocity computation laske_johdetut_ominaisuudet
- Visualisation function piirra_ominaisuudet

Each laske_* function accepts a context dict (konteksti) with keys:
  'maski'    – bool numpy array (nz, ny, nx), True = vortex grid point
  'dx'       – float, x grid spacing (m)
  'dy'       – float, y grid spacing (m)
  'x'        – 1-D numpy array, x cell-centre coordinates (m)
  'y'        – 1-D numpy array, y cell-centre coordinates (m)
  'zu'       – 1-D numpy array, z-coordinates (m, may be non-uniform)
  'u_cc'     – numpy array (nz, ny, nx), u at cell centres (m/s)
  'v_cc'     – numpy array (nz, ny, nx), v at cell centres (m/s)
  'w_cc'     – numpy array (nz, ny, nx), w at cell centres (m/s)
  'ds_stagn' – xr.Dataset with u, v, w on their native staggered grids
"""

from typing import Callable, NamedTuple

import numpy as np
from scipy.ndimage import convolve, distance_transform_edt

from kentta import vorticity


# ---------------------------------------------------------------------------
# Registry entry descriptor
# ---------------------------------------------------------------------------

class Ominaisuus(NamedTuple):
    """Describe one vortex property and its presentation metadata."""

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
# Geometry functions
# ---------------------------------------------------------------------------

def laske_tilavuus(konteksti: dict) -> float:
    '''Calculates vortex volume by summing voxel volumes.

    Volume = dx * dy * sum(counts_per_z_layer * dz_per_layer).
    Vertical grid spacing may be non-uniform.

    Uses: 'maski', 'dx', 'dy', 'zu'
    Returns: float, vortex volume in m³
    '''
    maski = konteksti['maski']
    dx    = konteksti['dx']
    dy    = konteksti['dy']
    zu    = konteksti['zu']
    diffs = np.diff(zu)
    # Last level repeats the previous spacing
    dz_full = np.append(diffs, diffs[-1])
    counts_per_layer = np.sum(maski, axis=(1, 2)).astype(float)
    return float(dx * dy * np.dot(counts_per_layer, dz_full))


def _rajaa_luuranko(maski, zu):
    '''Crops the vortex mask to its bounding box; returns crop, z-coords, and median dz.

    Uses: 'maski', 'zu'
    Returns: (maski_crop, zu_crop, dz_med)
    '''
    z_idx_arr, y_idx_arr, x_idx_arr = np.where(maski)
    z0, z1 = int(z_idx_arr.min()), int(z_idx_arr.max()) + 1
    y0, y1 = int(y_idx_arr.min()), int(y_idx_arr.max()) + 1
    x0, x1 = int(x_idx_arr.min()), int(x_idx_arr.max()) + 1
    maski_crop = maski[z0:z1, y0:y1, x0:x1]
    zu_crop    = zu[z0:z1]
    dz_med     = float(np.median(np.diff(zu)))
    return maski_crop, zu_crop, dz_med


def _resample_uniform_z(maski_crop, zu_crop, dz_med):
    '''Resamples the cropped mask to a uniform vertical grid (required for skeletonisation).

    Returns: maski_uniform (numpy bool array)
    '''
    if len(zu_crop) > 1:
        z_uniform = np.arange(zu_crop[0], zu_crop[-1] + dz_med * 0.5, dz_med)
    else:
        z_uniform = zu_crop.copy()
    z_idx = np.clip(
        np.searchsorted(zu_crop, z_uniform, side='left'),
        0, maski_crop.shape[0] - 1,
    )
    return maski_crop[z_idx, :, :]


def _greedy_path(pts_phys, start_idx):
    '''Orders skeleton points by greedy nearest-neighbour traversal.

    Returns an index list (order) into pts_phys.
    '''
    N = len(pts_phys)
    visited = np.zeros(N, dtype=bool)
    order = []
    cur = start_idx
    while len(order) < N:
        order.append(cur)
        visited[cur] = True
        dists = np.linalg.norm(pts_phys - pts_phys[cur], axis=1)
        dists[visited] = np.inf
        nxt = int(np.argmin(dists))
        if dists[nxt] == np.inf:
            break
        cur = nxt
    return order


def _järjestä_luurankopisteet(skel, dx, dy, dz_med):
    '''Orders skeleton voxels along the centerline with greedy nearest-neighbour traversal.

    Returns ordered physical-coordinate array of shape (N, 3), or None if < 2 points.
    '''
    skel_pts = np.argwhere(skel)
    if skel_pts.shape[0] < 2:
        return None
    pts_phys  = skel_pts * np.array([dz_med, dy, dx], dtype=float)
    kern      = np.ones((3, 3, 3), dtype=np.uint8)
    naap_lkm  = convolve(skel.astype(np.uint8), kern, mode='constant', cval=0)
    endpoints = np.where(naap_lkm[skel] <= 2)[0]
    start_idx = int(endpoints[0]) if len(endpoints) > 0 else 0
    order = _greedy_path(pts_phys, start_idx)
    return pts_phys[order]


def _valmistele_luuranko(konteksti: dict) -> None:
    '''Prepares and caches skeleton and distance-transform data for one vortex.

    Stores results in konteksti['_luuranko']:
        None  — if vortex has < 3 grid points
        dict  — keys: 'maski_uniform', 'dz_med', 'skel', 'edt', 'ordered_pts'

    Requires scikit-image (skimage.morphology.skeletonize) as a lazy import.
    Uses: 'maski', 'dx', 'dy', 'zu'
    '''
    try:
        from skimage.morphology import skeletonize
    except ImportError as exc:
        raise ImportError(
            'scikit-image puuttuu. Asenna se komennolla: sudo apt install python3-skimage'
        ) from exc

    maski = konteksti['maski']
    dx    = konteksti['dx']
    dy    = konteksti['dy']
    zu    = konteksti['zu']

    if maski.sum() < 3:
        konteksti['_luuranko'] = None
        return

    maski_crop, zu_crop, dz_med = _rajaa_luuranko(maski, zu)
    maski_uniform = _resample_uniform_z(maski_crop, zu_crop, dz_med)
    skel = skeletonize(maski_uniform).astype(bool)
    edt  = distance_transform_edt(maski_uniform, sampling=(dz_med, dy, dx))
    ordered_pts = _järjestä_luurankopisteet(skel, dx, dy, dz_med)
    konteksti['_luuranko'] = {
        'maski_uniform': maski_uniform, 'dz_med': dz_med,
        'skel': skel, 'edt': edt, 'ordered_pts': ordered_pts,
    }


def laske_pituus(konteksti: dict) -> float:
    '''Computes vortex centerline length as the sum of distances between ordered skeleton points.

    Uses: 'maski', 'dx', 'dy', 'zu' (or pre-computed '_luuranko' cache)
    Returns: float, centerline length (m); NaN if skeleton has < 2 points.
    '''
    if '_luuranko' not in konteksti:
        _valmistele_luuranko(konteksti)
    lr = konteksti['_luuranko']
    if lr is None:
        return float('nan')
    ordered_pts = lr['ordered_pts']
    if ordered_pts is None or len(ordered_pts) < 2:
        return float('nan')
    return float(np.sum(np.linalg.norm(np.diff(ordered_pts, axis=0), axis=1)))


def laske_paksuus(konteksti: dict) -> float:
    '''Computes mean vortex thickness (local radius) via Euclidean distance transform.

    Thickness = 2 × mean(EDT values at skeleton points).

    Uses: 'maski', 'dx', 'dy', 'zu' (or pre-computed '_luuranko' cache)
    Returns: float, mean vortex thickness (m); NaN if skeleton is empty.
    '''
    if '_luuranko' not in konteksti:
        _valmistele_luuranko(konteksti)
    lr = konteksti['_luuranko']
    if lr is None:
        return float('nan')
    skel_edt = lr['edt'][lr['skel']]
    return float(2.0 * np.mean(skel_edt)) if skel_edt.size > 0 else float('nan')


def laske_kaarevuus(konteksti: dict) -> float:
    '''Computes mean Menger curvature along the skeleton centerline.

    Menger curvature at each point = 4 * area(ABC) / (|AB| * |BC| * |CA|).
    Uses three consecutive ordered skeleton points A, B, C.

    Uses: 'maski', 'dx', 'dy', 'zu' (or pre-computed '_luuranko' cache)
    Returns: float, mean Menger curvature (m⁻¹); NaN if < 3 skeleton points.
    '''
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
    for i in range(1, len(ordered_pts) - 1):
        A, B, C = ordered_pts[i - 1], ordered_pts[i], ordered_pts[i + 1]
        denom = np.linalg.norm(C - B) * np.linalg.norm(B - A) * np.linalg.norm(C - A)
        if denom > 0:
            area = 0.5 * np.linalg.norm(np.cross(C - A, B - A))
            kappas.append(4.0 * area / denom)
    return float(np.mean(kappas)) if kappas else nan


# ---------------------------------------------------------------------------
# Centroid helpers (not in registry — used internally for realised velocity)
# ---------------------------------------------------------------------------

def laske_kesk_x(konteksti: dict) -> float:
    '''Mass-centre x-coordinate. Uses: maski, x.'''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    _, _, x_idx = np.where(maski)
    return float(np.mean(konteksti['x'][x_idx]))


def laske_kesk_y(konteksti: dict) -> float:
    '''Mass-centre y-coordinate. Uses: maski, y.'''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    _, y_idx, _ = np.where(maski)
    return float(np.mean(konteksti['y'][y_idx]))


def laske_kesk_z(konteksti: dict) -> float:
    '''Mass-centre z-coordinate. Uses: maski, zu.'''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    z_idx, _, _ = np.where(maski)
    return float(np.mean(konteksti['zu'][z_idx]))


# ---------------------------------------------------------------------------
# Velocity functions
# ---------------------------------------------------------------------------

def laske_nopeus_enn_u(konteksti: dict) -> float:
    '''Mean u-velocity over vortex cells (predicted). Uses: maski, u_cc.'''
    maski = konteksti['maski']
    return float(np.nanmean(konteksti['u_cc'][maski])) if maski.any() else float('nan')


def laske_nopeus_enn_v(konteksti: dict) -> float:
    '''Mean v-velocity over vortex cells (predicted). Uses: maski, v_cc.'''
    maski = konteksti['maski']
    return float(np.nanmean(konteksti['v_cc'][maski])) if maski.any() else float('nan')


def laske_nopeus_enn_w(konteksti: dict) -> float:
    '''Mean w-velocity over vortex cells (predicted). Uses: maski, w_cc.'''
    maski = konteksti['maski']
    return float(np.nanmean(konteksti['w_cc'][maski])) if maski.any() else float('nan')


def laske_pyörteysmagnituudi(konteksti: dict) -> float:
    '''Sum of |ω| = √(ω₁²+ω₂²+ω₃²) over vortex cells. Uses: maski, ds_stagn.'''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    omega = vorticity(konteksti['ds_stagn'])
    mag = np.sqrt(omega['omega_1'].values**2
                  + omega['omega_2'].values**2
                  + omega['omega_3'].values**2)
    return float(np.nansum(mag[maski]))


def laske_helisiteetti(konteksti: dict) -> float:
    '''Sum of H = u·ω over vortex cells. Uses: maski, u_cc, v_cc, w_cc, ds_stagn.'''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    omega = vorticity(konteksti['ds_stagn'])
    hel = (konteksti['u_cc'] * omega['omega_1'].values
           + konteksti['v_cc'] * omega['omega_2'].values
           + konteksti['w_cc'] * omega['omega_3'].values)
    return float(np.nansum(hel[maski]))


def laske_kineettinen_energia(konteksti: dict) -> float:
    '''Sum of ½(u²+v²+w²) over vortex cells. Uses: maski, u_cc, v_cc, w_cc.'''
    maski = konteksti['maski']
    if not maski.any():
        return float('nan')
    return float(np.nansum(
        0.5 * (konteksti['u_cc'][maski]**2
               + konteksti['v_cc'][maski]**2
               + konteksti['w_cc'][maski]**2)
    ))


# ---------------------------------------------------------------------------
# Registry — add new quantities here
# ---------------------------------------------------------------------------

OMINAISUUDET: list = [
    # Geometry
    Ominaisuus('tilavuus',  laske_tilavuus,  'geometria', 'Tilavuus',              'm³'),
    Ominaisuus('pituus',    laske_pituus,    'geometria', 'Kokonaispituus',         'm'),
    Ominaisuus('paksuus',   laske_paksuus,   'geometria', 'Keskimääräinen paksuus', 'm'),
    Ominaisuus('kaarevuus', laske_kaarevuus, 'geometria', 'Kaarevuus',              'm⁻¹'),
    # Velocity — predicted (dashed) and realised (solid); all six share one subplot.
    Ominaisuus('nopeus_enn_u', laske_nopeus_enn_u, 'dynamiikka', 'Nopeus', 'm s⁻¹',
               'dynamiikka', 'u (enn.)', '--', 'C0'),
    Ominaisuus('nopeus_enn_v', laske_nopeus_enn_v, 'dynamiikka', 'Nopeus', 'm s⁻¹',
               'dynamiikka', 'v (enn.)', '--', 'C1'),
    Ominaisuus('nopeus_enn_w', laske_nopeus_enn_w, 'dynamiikka', 'Nopeus', 'm s⁻¹',
               'dynamiikka', 'w (enn.)', '--', 'C2'),
    Ominaisuus('nopeus_tot_u', None, 'dynamiikka', 'Nopeus', 'm s⁻¹',
               'dynamiikka', 'u (tot.)', '-',  'C0'),
    Ominaisuus('nopeus_tot_v', None, 'dynamiikka', 'Nopeus', 'm s⁻¹',
               'dynamiikka', 'v (tot.)', '-',  'C1'),
    Ominaisuus('nopeus_tot_w', None, 'dynamiikka', 'Nopeus', 'm s⁻¹',
               'dynamiikka', 'w (tot.)', '-',  'C2'),
    # Kinetic energy and vorticity
    Ominaisuus('kineettinen_energia', laske_kineettinen_energia, 'dynamiikka',
               'Kineettinen energia', 'm² s⁻²'),
    Ominaisuus('pyörteysmagnituudi',  laske_pyörteysmagnituudi,  'dynamiikka',
               'Pyörteisyysmagnituudi', 's⁻¹'),
    Ominaisuus('helisiteetti',        laske_helisiteetti,        'dynamiikka',
               'Helisiteetti', 'm s⁻²'),
]


# ---------------------------------------------------------------------------
# Batch computation wrapper
# ---------------------------------------------------------------------------

def laske_apu_ominaisuudet(konteksti: dict) -> dict:
    '''Computes centroid coordinates required for laske_johdetut_ominaisuudet.

    Returns: dict with keys '_kesk_x', '_kesk_y', '_kesk_z'
    '''
    return {
        '_kesk_x': laske_kesk_x(konteksti),
        '_kesk_y': laske_kesk_y(konteksti),
        '_kesk_z': laske_kesk_z(konteksti),
    }


def laske_pyörteen_ominaisuudet(konteksti: dict) -> dict:
    '''Computes all registered vortex properties for one timestep.

    Registry entries with funktio=None are skipped here; their values are filled
    in by laske_johdetut_ominaisuudet after all timesteps have been processed.

    Returns:
        dict: keys from OMINAISUUDET + '_kesk_x', '_kesk_y', '_kesk_z'
    '''
    # Compute and cache the skeleton once; skeleton-based functions reuse it.
    _valmistele_luuranko(konteksti)
    omn = {o.avain: o.funktio(konteksti) for o in OMINAISUUDET if o.funktio is not None}
    omn.update(laske_apu_ominaisuudet(konteksti))
    return omn


def laske_johdetut_ominaisuudet(ominaisuus_lista: list) -> None:
    '''Fills in realised centroid velocities into ominaisuus_lista (in-place).

    Must be called after all timesteps have been computed and the list is sorted
    by time. Uses central differences at interior points and one-sided at endpoints.

    Modifies keys: 'nopeus_tot_u', 'nopeus_tot_v', 'nopeus_tot_w'
    '''
    nan = float('nan')
    n   = len(ominaisuus_lista)
    for i, d in enumerate(ominaisuus_lista):
        if n < 2:
            d['nopeus_tot_u'] = d['nopeus_tot_v'] = d['nopeus_tot_w'] = nan
            continue
        if i == 0:
            prev, nxt = ominaisuus_lista[0], ominaisuus_lista[1]
        elif i == n - 1:
            prev, nxt = ominaisuus_lista[n - 2], ominaisuus_lista[n - 1]
        else:
            prev, nxt = ominaisuus_lista[i - 1], ominaisuus_lista[i + 1]
        dt = nxt['aika'] - prev['aika']
        if dt == 0:
            d['nopeus_tot_u'] = d['nopeus_tot_v'] = d['nopeus_tot_w'] = nan
        else:
            d['nopeus_tot_u'] = (nxt['_kesk_x'] - prev['_kesk_x']) / dt
            d['nopeus_tot_v'] = (nxt['_kesk_y'] - prev['_kesk_y']) / dt
            d['nopeus_tot_w'] = (nxt['_kesk_z'] - prev['_kesk_z']) / dt


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def _piirra_teema_akseli(ax, grp, ominaisuus_lista, ajat, kand_flat):
    '''Draws all quantities that share one subplot axis.'''
    for omn in grp:
        arvot = [d.get(omn.avain, float('nan')) for d in ominaisuus_lista]
        ax.plot(ajat, arvot, label=omn.label, linestyle=omn.linestyle, color=omn.vari)
        if kand_flat and omn.funktio is not None:
            kand_ajat  = [d['aika'] for d in kand_flat]
            kand_arvot = [d.get(omn.avain, float('nan')) for d in kand_flat]
            ax.plot(kand_ajat, kand_arvot, 'x', color=omn.vari, zorder=3)
    ax.set_xlabel('Aika (s)')
    ax.set_ylabel(f'{grp[0].otsikko} ({grp[0].yksikkö})')
    ax.set_title(grp[0].otsikko)
    if any(o.label is not None for o in grp):
        ax.legend()


def _build_subplot_grupit(lista):
    '''Groups registry entries by their subplot_avain (or avain if unset).'''
    grupit = {}
    for omn in lista:
        gkey = omn.subplot_avain if omn.subplot_avain is not None else omn.avain
        grupit.setdefault(gkey, []).append(omn)
    return grupit


def _piirra_teema(teema, lista, ominaisuus_lista, ajat, kand_flat, kuvatiedostopohja):
    '''Draws all quantities for one theme into a single figure and saves it.'''
    import matplotlib.pyplot as plt

    subplot_grupit = _build_subplot_grupit(lista)
    n = len(subplot_grupit)
    ncols, nrows = 2, (n + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes_flat = np.array(axes).flatten()
    for ax, (_, grp) in zip(axes_flat, subplot_grupit.items()):
        _piirra_teema_akseli(ax, grp, ominaisuus_lista, ajat, kand_flat)
    for ax in axes_flat[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    tiedosto = f'{kuvatiedostopohja}_{teema}.png'
    fig.savefig(tiedosto, dpi=150)
    plt.close(fig)
    print(f'Ominaisuuskuva tallennettu: {tiedosto}')


def piirra_ominaisuudet(ominaisuus_lista: list, kuvatiedostopohja: str,
                        kandidaatit_lista: list = None) -> None:
    '''Plots vortex properties as a function of time, one PNG per theme.

    Registry entries sharing the same subplot_avain are drawn on the same axis.
    kandidaatit_lista provides candidate-vortex data points marked with 'x'.

    Args:
        ominaisuus_lista: list of dicts (keys 'aika' + property keys), sorted by time
        kuvatiedostopohja: output filename base (without extension)
        kandidaatit_lista: optional list-of-lists of candidate dicts per timestep
    '''
    teemat: dict = {}
    for omn in OMINAISUUDET:
        teemat.setdefault(omn.teema, []).append(omn)
    ajat     = [d['aika'] for d in ominaisuus_lista]
    kand_flat = [d for step in kandidaatit_lista for d in step] if kandidaatit_lista else []
    for teema, lista in teemat.items():
        _piirra_teema(teema, lista, ominaisuus_lista, ajat, kand_flat, kuvatiedostopohja)

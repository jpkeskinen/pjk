#!/usr/bin/env python3

# Kirjasto Palm-tulosten jälkikäsittelyä varten.

# Jukka-Pekka Keskinen
# 2025–2026

import click
import numpy as np
import xarray as xr
from datetime import datetime

from kentta import Q
from geometria import topo3d, lad3d
from skaalat import zi, wt, ut
import pyörteet as pr


@click.group()
def cli():
    """PJK – PALM-tulosten jälkikäsittelykirjasto."""
    pass


def _rajaa_koordinaatit(aika_tiedostot, sp_dims, sp_coords):
    """Laskee kaikkien välitiedostojen ei-nolla-arvojen pienimmän rajaavan alueen.

    Palauttaa uuden sp_coords-sanakirjan, jossa koordinaatit on rajattu
    minimiarvoiseen alueeseen joka kattaa kaiken ei-nolla-datan.
    """
    bounds = {d: [np.inf, -np.inf] for d in sp_dims}
    for tiedostot in aika_tiedostot.values():
        for fn in tiedostot:
            with xr.open_dataarray(fn, decode_timedelta=False) as da:
                vals = da.squeeze().values
                mask = vals != 0
                if not mask.any():
                    continue
                for di, d in enumerate(sp_dims):
                    other_axes = tuple(i for i in range(len(sp_dims)) if i != di)
                    proj = mask.any(axis=other_axes)
                    idxs = np.where(proj)[0]
                    if idxs.size > 0:
                        coords_d = da.coords[d].values
                        bounds[d][0] = min(bounds[d][0], float(coords_d[idxs[0]]))
                        bounds[d][1] = max(bounds[d][1], float(coords_d[idxs[-1]]))
    uudet = {}
    for d in sp_dims:
        lo, hi = bounds[d]
        if np.isinf(lo):
            uudet[d] = sp_coords[d]
        else:
            maski = (sp_coords[d] >= lo) & (sp_coords[d] <= hi)
            uudet[d] = sp_coords[d][maski]
    return uudet


def _kirjoita_kehykset(aika_tiedostot, output, spatial_dims, spatial_coords, varnimi='__xarray_dataarray_variable__', attrs=None):
    """Yhdistää aika-askeltiedostot tulostiedostoksi yksi aika-askel kerrallaan.

    aika_tiedostot: dict {aika_arvo: [tiedostopolku, ...]}
    spatial_dims: listan ulostulotiedoston ulottuvuuksien nimet
    spatial_coords: dict {ulottuvuuden_nimi: koordinaattitaulukko}
    Kustakin ajanhetkestä ladataan kehykset ja otetaan np.maximum.
    """
    import netCDF4
    all_times = sorted(aika_tiedostot.keys())
    spatial_shape = tuple(len(spatial_coords[d]) for d in spatial_dims)

    coord_idx = {}
    for d in spatial_dims:
        coord_idx[d] = {float(v): i for i, v in enumerate(spatial_coords[d])}

    first_file = aika_tiedostot[all_times[0]][0]
    with xr.open_dataarray(first_file, chunks={}, decode_timedelta=False) as sample:
        dtype = sample.dtype

    with netCDF4.Dataset(output, 'w', format='NETCDF4') as nc:
        nc.creation_time = datetime.now().isoformat()
        if attrs:
            for key, value in attrs.items():
                setattr(nc, key, value)
        nc.createDimension('time', len(all_times))
        time_var = nc.createVariable('time', 'f8', ('time',))
        time_var.axis = 'T'
        time_var.units = 'seconds'
        time_var.long_name = 'time'
        time_var.standard_name = 'time'
        for name in spatial_dims:
            values = spatial_coords[name]
            nc.createDimension(name, len(values))
            nc.createVariable(name, 'f8', (name,))[:] = values
        data_var = nc.createVariable(
            varnimi, dtype,
            ('time',) + tuple(spatial_dims), fill_value=False)
        for i, t in enumerate(all_times):
            result = np.zeros(spatial_shape, dtype=dtype)
            for fn in aika_tiedostot[t]:
                with xr.open_dataarray(fn, decode_timedelta=False) as da:
                    vals = da.values[0]
                    if vals.shape == spatial_shape:
                        np.maximum(result, vals, out=result)
                    else:
                        out_idx = []
                        file_idx = []
                        for d in spatial_dims:
                            oi, fi = [], []
                            for k, v in enumerate(da.coords[d].values):
                                key = float(v)
                                if key in coord_idx[d]:
                                    oi.append(coord_idx[d][key])
                                    fi.append(k)
                            out_idx.append(np.array(oi))
                            file_idx.append(np.array(fi))
                        mesh = np.ix_(*out_idx)
                        file_mesh = np.ix_(*file_idx)
                        result[mesh] = np.maximum(result[mesh], vals[file_mesh])
            time_var[i] = t
            data_var[i] = result


def _ratkaise_tiedostot(pids_tiedosto, data_tiedosto, nest):
    """Palauttaa syötetiedostojen polut sisäketunnisteella tai ilman."""
    suffix = f'_{nest}' if nest else ''
    if pids_tiedosto is None:
        pids_tiedosto = f'PIDS_STATIC{suffix}'
    if data_tiedosto is None:
        data_tiedosto = f'DATA_3D_NETCDF{suffix}'
    for polku in [pids_tiedosto, data_tiedosto]:
        if not click.Path(exists=True).convert(polku, None, None):
            raise click.ClickException(f"Tiedostoa ei löydy: '{polku}'")
    return pids_tiedosto, data_tiedosto


@cli.command('topo3d')
@click.argument('pids_tiedosto', default=None, required=False)
@click.argument('data_tiedosto', default=None, required=False)
@click.option('-n', '--nest', default=None, metavar='TUNNISTE',
              help='Pesän tunniste; käyttää tiedostoja PIDS_STATIC_TUNNISTE ja DATA_3D_NETCDF_TUNNISTE')
@click.option('-o', '--output', 'tinimi', default='topo.nc', show_default=True,
              help='Tulostiedoston nimi')
def topo3d_komento(pids_tiedosto, data_tiedosto, nest, tinimi):
    """Luo topografiamaskin PIDS_STATIC- ja 3D-DATA-tiedostojen pohjalta."""
    import xarray as xr
    pids_tiedosto, data_tiedosto = _ratkaise_tiedostot(pids_tiedosto, data_tiedosto, nest)
    print(f'Luodaan topografiamaski.')
    print(f'  PIDS-tiedosto: {pids_tiedosto}')
    print(f'  Data-tiedosto: {data_tiedosto}')
    print(f'  Tulostiedosto: {tinimi}')
    with xr.open_dataset(pids_tiedosto,decode_timedelta=False) as dspids, \
         xr.open_dataset(data_tiedosto,decode_timedelta=False) as dsdata:
        topo3d(dspids, dsdata, tinimi=tinimi)
    print(f'Topografiamaski tallennettu: {tinimi}')


@cli.command('lad3d')
@click.argument('pids_tiedosto', default=None, required=False)
@click.argument('data_tiedosto', default=None, required=False)
@click.option('-n', '--nest', default=None, metavar='TUNNISTE',
              help='Sisäkkeen tunniste; käyttää tiedostoja PIDS_STATIC_TUNNISTE ja DATA_3D_NETCDF_TUNNISTE')
@click.option('-o', '--output', 'ladnimi', default='lad.nc', show_default=True,
              help='Tulostiedoston nimi')
def lad3d_komento(pids_tiedosto, data_tiedosto, nest, ladnimi):
    """Luo LAD-maskin PIDS_STATIC- ja 3D-DATA-tiedostojen pohjalta."""
    import xarray as xr
    pids_tiedosto, data_tiedosto = _ratkaise_tiedostot(pids_tiedosto, data_tiedosto, nest)
    print(f'Luodaan LAD-maski.')
    print(f'  PIDS-tiedosto: {pids_tiedosto}')
    print(f'  Data-tiedosto: {data_tiedosto}')
    print(f'  Tulostiedosto: {ladnimi}')
    with xr.open_dataset(pids_tiedosto,decode_timedelta=False) as dspids, \
         xr.open_dataset(data_tiedosto,decode_timedelta=False) as dsdata:
        lad3d(dspids, dsdata, ladnimi=ladnimi)
    print(f'LAD-maskki tallennettu: {ladnimi}')


@cli.command('pyörteet-radat')
@click.argument('tiedosto', type=click.Path(exists=True))
@click.option('-q', '--qa', 'Qa', default=0.5, show_default=True,
              help='Q-kriteerin kynnysarvo')
@click.option('-k', '--qk', 'Qk', default=100, show_default=True,
              help='Pyörteen minimikoko hilapisteinä')
@click.option('-p', '--pyorre', 'pyörre_sija', default=None, type=int,
              help='Seurattavan pyörteen kokojärjestysnumero, 1=suurin (oletus: 10; --alue-tilassa: paikallinen järjestys)')
@click.option('-d', '--debug', is_flag=True,
              help='Tulosta lisätietoja pyörteiden tunnistuksesta ja seurannasta')
@click.option('--alue', nargs=6, type=float, default=None, metavar='XMIN XMAX YMIN YMAX ZMIN ZMAX',
              help='Seurattavien pyörteiden hakualue koordinaatteina')
@click.option('-o', '--output', 'output', default='pyörteet.nc', show_default=True,
              help='Tulostiedoston nimi')
@click.option('-m', '--ominaisuudet', is_flag=True,
              help='Laske ja piirrä pyörteen geometriset ominaisuudet ajassa (vain -p-tilassa).')
@click.option('-O', '--optimoi', is_flag=True,
              help='Tuota pienempi tulostiedosto rajaamalla netCDF pyörteiden ratojen pienimpään rajaavaan alueeseen.')
@click.option('-w', '--painot', nargs=4, type=float, default=(1.0, 1.0, 1.0, 1.0), show_default=True,
              metavar='W_ET W_VOL W_KE W_VORT',
              help='Painokertoimet kandidaattien pisteytyksessä: etäisyys, tilavuus, kineettinen energia, pyörteysmagnituudi.')
def pyörteet_radat_komento(tiedosto, Qa, Qk, pyörre_sija, debug, alue, output, ominaisuudet, optimoi, painot):
    """Identifies vortices using Q-criterion and tracks their backward trajectories in time.
    
    OPERATION MODES:
    
    1. SINGLE VORTEX MODE (default):
       - Tracks a single vortex by global size rank (use -p option)
       - Without -p: defaults to rank 1 (largest vortex)
       - With -p N: tracks the N-th largest vortex
       - Workflow:
         a) Identify all vortices at latest timestep
         b) Select vortex by size rank
         c) Back-track through all earlier timesteps
         d) Output: 1 vortex trajectory in NetCDF file
       - Optional: compute and plot geometric properties (-m flag)
    
    2. LOCAL AREA MODE (with --alue, no -p):
       - Tracks all vortices within a 3D bounding box
       - Workflow:
         a) Identify vortices at latest timestep
         b) Find all vortices intersecting --alue region
         c) Back-track each vortex independently through time
         d) Output: Multiple vortex trajectories in one NetCDF file
       - Useful for analyzing vortices in specific region (e.g., near terrain)
    
    3. LOCAL VORTEX MODE (with --alue and -p):
       - Combines modes 1 and 2: tracks single vortex from local area
       - Useful when global ranking is not relevant
       - Tracks by local size rank within the --alue region
    
    ALGORITHM:
    1. Load input file and validate required variables
    2. Identify vortices at final timestep using Q-criterion (Q > Qa)
    3. Filter by minimum size (Qk grid points)
    4. Select target vortex(es) based on mode
    5. For each target vortex, back-track to earlier timesteps using two-step
       prediction-and-matching algorithm (see pr.etsi_edellinen for details)
    6. Write output file with vortex trajectories
    7. (Optional) Compute and visualize geometric properties
    
    PARAMETERS:
    - Qa: Q-criterion threshold; lower = more vortices
    - Qk: Minimum vortex size; excludes noise/small structures
    - -w: Weighting for candidate matching (distance, volume, energy, vorticity)
    """
    import os, sys, xarray as xr, numpy as np
    from scipy.ndimage import label

    # Validate option combinations
    if ominaisuudet and alue is not None and pyörre_sija is None:
        raise click.UsageError('--ominaisuudet toimii vain yksittäisen pyörteen tilassa (ilman --alue tai --alue -p yhdistelmällä).')

    # Print operation mode summary
    print(f'Tunnistetaan pyörteet ja seurataan ratoja ajassa taaksepäin.')
    print(f'  Tiedosto: {tiedosto}  |  Tulostiedosto: {output}')
    print(f'  Q-kynnys: {Qa}  |  Min.koko: {Qk}')
    
    # Print mode-specific information
    if alue is not None and pyörre_sija is None:
        # Local area mode: all vortices in region
        xmin, xmax, ymin, ymax, zmin, zmax = alue
        print(f'  Tila: aluetila')
        print(f'    - Hakualue: x=[{xmin}, {xmax}], y=[{ymin}, {ymax}], z=[{zmin}, {zmax}]')
    elif alue is not None:
        # Local vortex mode: single vortex in region
        xmin, xmax, ymin, ymax, zmin, zmax = alue
        sija = pyörre_sija if pyörre_sija is not None else 10
        print(f'  Tila: yksittäinen pyörre')
        print(f'    - Paikallinen kokosija: {sija}')
        print(f'    - Hakualue: x=[{xmin}, {xmax}], y=[{ymin}, {ymax}], z=[{zmin}, {zmax}]')
    else:
        # Single vortex mode: global rank
        sija = pyörre_sija if pyörre_sija is not None else 10
        print(f'  Tila: yksittäinen pyörre')
        print(f'    - Globaali kokosija: {sija}')

    with xr.open_dataset(tiedosto, decode_timedelta=False, chunks={'time': 1}) as dss:
        pr.tarkista_syötetiedosto(dss)
        ds = dss

        print(f'  Aika-askel: {ds.time.isel(time=-1).data - ds.time.isel(time=-2).data:.1f} s')
        ds_init = ds.isel(time=-1).compute()
        QD = Q(ds_init).drop_vars(['xu', 'yv', 'zw_3d'])
        Pnk, _ = label(xr.where(QD > Qa, 1, 0))
        Pn, Pl = pr.harvennus(Pnk, Qk)

        if alue is not None and pyörre_sija is None:
            # ================================================================
            # LOCAL AREA MODE: Track all vortices in the search region
            # ================================================================
            print('Etsitään pyörteitä hakualueelta.')
            alue_pyörteet = pr.etsi_alueen_pyörteet(Pn, QD, alue)
            print(f'Löydettiin {len(alue_pyörteet)} pyörrettä hakualueelta.')
            if not alue_pyörteet:
                raise click.ClickException('Hakualueelta ei löytynyt pyörteitä.')
            
            from collections import defaultdict
            temp_tiedostot = []  # Temporary frame files created during tracking
            aika_ryhmät = defaultdict(list)  # Group frames by timestep for output
            try:
                # Track each vortex found in the region
                for rank_idx, pi in enumerate(alue_pyörteet, start=1):
                    # Extract individual vortex and relabel to rank_idx
                    Pn_i = Pn.copy()
                    Pn_i[Pn_i != pi] = 0       # Clear all other vortices
                    Pn_i[Pn_i == pi] = rank_idx  # Relabel to sequential rank
                    Pxr_init = xr.DataArray(Pn_i, coords=QD.coords, dims=QD.dims).expand_dims('time')

                    # Save initial timestep
                    fn0 = f'_vortex_{rank_idx}_t0.nc'
                    Pxr_init.to_netcdf(fn0)
                    temp_tiedostot.append(fn0)
                    aika_ryhmät[float(Pxr_init.time.values[0])].append(fn0)

                    # Start backward tracking
                    Pxr_uusi = Pxr_init.copy()
                    del Pxr_init
                    j, jatkuu = 1, True  # j = time step counter, jatkuu = continue flag
                    etikeetti = f'  Seurataan pyörrettä {rank_idx}/{len(alue_pyörteet)}'
                    print(f'{etikeetti}: ', end='', flush=True)
                    stop_syy = 'täysi rata'  # Reason for tracking termination
                    
                    # Backward tracking loop: continue until reaching first timestep or vortex is lost
                    while j < ds.time.size and jatkuu:
                        # Call etsi_edellinen with smaller size threshold (Qk/5) for robustness
                        # Negative j indicates backward time direction
                        tulos = pr.etsi_edellinen(ds, Pxr_uusi, rank_idx, -j,
                                                  Q_koko=int(Qk / 5), Qa=Qa, debug=debug, painot=painot)
                        if tulos is None:
                            # Vortex could not be matched in previous timestep (lost)
                            stop_syy = 'kadonnut'
                            jatkuu = False
                        elif isinstance(tulos, str):
                            # Vortex has left the computational domain
                            stop_syy = f'reuna {tulos}'  # tulos = edge direction code
                            jatkuu = False
                        else:
                            # Match found: vortex continues backward in time
                            Pxr_uusi = tulos
                            print(f'\r{etikeetti}: aika-askel {j}/{ds.time.size - 1}', end='', flush=True)
                            # Save this timestep
                            fn = f'_vortex_{rank_idx}_t{j}.nc'
                            Pxr_uusi.to_netcdf(fn)
                            temp_tiedostot.append(fn)
                            aika_ryhmät[float(Pxr_uusi.time.values[0])].append(fn)
                            j += 1
                    
                    # Print tracking summary
                    print(f'\r{etikeetti}: aika-askel {j - 1}/{ds.time.size - 1} ({stop_syy})')

                # Combine all frame files into single output NetCDF
                sp_dims = list(QD.dims)
                sp_coords = {d: QD.coords[d].values for d in sp_dims}
                if optimoi:
                    # Optionally shrink output file by cropping unused regions
                    sp_coords = _rajaa_koordinaatit(aika_ryhmät, sp_dims, sp_coords)
                _kirjoita_kehykset(aika_ryhmät, output, sp_dims, sp_coords, varnimi='pyörre', attrs={'Qa': Qa, 'Qk': Qk})
            finally:
                # Clean up temporary frame files
                for nimi in temp_tiedostot:
                    if os.path.exists(nimi):
                        os.remove(nimi)

        else:
            # Yksittäisen pyörteen tila
            if pyörre_sija is None:
                pyörre_sija = 10
            if pyörre_sija < 1:
                raise click.BadParameter('täytyy olla vähintään 1.', param_hint="'-p'")

            if alue is not None:
                # Valitaan pyörre paikallisen kokosijan mukaan hakualueelta
                print('Etsitään pyörteitä hakualueelta.')
                alue_pyörteet = pr.etsi_alueen_pyörteet(Pn, QD, alue)
                if not alue_pyörteet:
                    raise click.ClickException('Hakualueelta ei löytynyt pyörteitä.')
                koot = sorted([(p, int(np.count_nonzero(Pn == p))) for p in alue_pyörteet],
                              key=lambda x: -x[1])
                if pyörre_sija > len(koot):
                    raise click.ClickException(
                        f'--pyörre={pyörre_sija}, mutta hakualueelta löytyi vain {len(koot)} pyörrettä '
                        f'(Qa={Qa}, Qk={Qk}).')
                pi, pikoko = koot[pyörre_sija - 1]
                print(f'Valittu pyörre: hakualueen kokosija {pyörre_sija}/{len(koot)}, koko {pikoko} hp')
            else:
                if pyörre_sija > Pl:
                    raise click.ClickException(
                        f'--pyörre={pyörre_sija}, mutta löytyi vain {Pl} pyörrettä '
                        f'(Qa={Qa}, Qk={Qk}).')
                pilkm = np.zeros(Pl)
                for i in range(1, Pl + 1):
                    pilkm[i - 1] = np.count_nonzero(Pn == i)
                pi = np.argmax(pilkm == np.sort(pilkm)[-pyörre_sija]) + 1
                print(f'Valittu pyörre: kokosija {pyörre_sija}/{Pl}, koko {int(pilkm[pi-1])} hp')
            Pn[Pn != pi] = 0
            Pxr = xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).rename('pyörre').expand_dims('time')

            if ominaisuudet:
                ominaisuus_lista = []
                kandidaatit_lista = [] if debug else None
                omn_dx = float(QD.coords['x'].values[1] - QD.coords['x'].values[0])
                omn_dy = float(QD.coords['y'].values[1] - QD.coords['y'].values[0])

            frame_files = []
            aika_tiedostot = {}
            try:
                fn0 = '_frame_t0.nc'
                Pxr.to_netcdf(fn0)
                frame_files.append(fn0)
                aika_tiedostot[float(Pxr.time.values[0])] = [fn0]

                if ominaisuudet:
                    _pxr_x  = Pxr.coords['x'].values
                    _pxr_y  = Pxr.coords['y'].values
                    _pxr_zu = Pxr.coords['zu_3d'].values
                    _ds_stagn_init = xr.Dataset(
                        {v: ds_init[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}
                    )
                    _ds_vel = _ds_stagn_init.interp(
                        xu=xr.DataArray(ds_init.x.values, dims='x'),
                        yv=xr.DataArray(ds_init.y.values, dims='y'),
                        zw_3d=xr.DataArray(ds_init.zu_3d.values, dims='zu_3d'),
                    )
                    konteksti = {
                        'maski': (Pxr.squeeze().values == pi).astype(bool),
                        'dx': omn_dx, 'dy': omn_dy,
                        'x': _pxr_x, 'y': _pxr_y, 'zu': _pxr_zu,
                        'u_cc': _ds_vel['u'].values,
                        'v_cc': _ds_vel['v'].values,
                        'w_cc': _ds_vel['w'].values,
                        'ds_stagn': _ds_stagn_init,
                    }
                    omn = pr.laske_pyörteen_ominaisuudet(konteksti)
                    omn['aika'] = float(Pxr.time.values[0])
                    ominaisuus_lista.append(omn)

                Pxr_uusi = Pxr.copy()
                del Pxr
                j, jatkuu = 1, True
                print('  Seurataan rataa: ', end='', flush=True)
                stop_syy = 'täysi rata'
                while j < ds.time.size and jatkuu:
                    tulos = pr.etsi_edellinen(
                        ds, Pxr_uusi, pi, -j, Q_koko=int(Qk / 5), Qa=Qa, debug=debug,
                        kandidaatit_out=kandidaatit_lista if ominaisuudet else None, painot=painot)
                    if tulos is None:
                        stop_syy = 'kadonnut'
                        jatkuu = False
                    elif isinstance(tulos, str):
                        stop_syy = f'reuna {tulos}'
                        jatkuu = False
                    else:
                        Pxr_uusi = tulos
                        print(f'\r  Seurataan rataa: aika-askel {j}/{ds.time.size - 1}', end='', flush=True)
                        fn = f'_frame_t{j}.nc'
                        Pxr_uusi.to_netcdf(fn)
                        frame_files.append(fn)
                        aika_tiedostot[float(Pxr_uusi.time.values[0])] = [fn]
                        if ominaisuudet:
                            _pxr_x  = Pxr_uusi.coords['x'].values
                            _pxr_y  = Pxr_uusi.coords['y'].values
                            _pxr_zu = Pxr_uusi.coords['zu_3d'].values
                            _ds_sub = ds.sel(
                                time=float(Pxr_uusi.time.values[0]), method='nearest'
                            ).sel(
                                x=slice(_pxr_x[0], _pxr_x[-1]),
                                xu=slice(_pxr_x[0], _pxr_x[-1]),
                                y=slice(_pxr_y[0], _pxr_y[-1]),
                                yv=slice(_pxr_y[0], _pxr_y[-1]),
                                zu_3d=slice(_pxr_zu[0], _pxr_zu[-1]),
                                zw_3d=slice(_pxr_zu[0], _pxr_zu[-1]),
                            ).compute()
                            _ds_stagn = xr.Dataset(
                                {v: _ds_sub[v].reset_coords(drop=True) for v in ['u', 'v', 'w']}
                            )
                            _ds_vel = _ds_stagn.interp(
                                xu=xr.DataArray(_ds_sub.x.values, dims='x'),
                                yv=xr.DataArray(_ds_sub.y.values, dims='y'),
                                zw_3d=xr.DataArray(_ds_sub.zu_3d.values, dims='zu_3d'),
                            )
                            konteksti = {
                                'maski': (Pxr_uusi.squeeze().values == pi).astype(bool),
                                'dx': omn_dx, 'dy': omn_dy,
                                'x': _pxr_x, 'y': _pxr_y, 'zu': _pxr_zu,
                                'u_cc': _ds_vel['u'].values,
                                'v_cc': _ds_vel['v'].values,
                                'w_cc': _ds_vel['w'].values,
                                'ds_stagn': _ds_stagn,
                            }
                            omn = pr.laske_pyörteen_ominaisuudet(konteksti)
                            omn['aika'] = float(Pxr_uusi.time.values[0])
                            ominaisuus_lista.append(omn)
                        j += 1
                print(f'\r  Seurataan rataa: aika-askel {j - 1}/{ds.time.size - 1} ({stop_syy})')

                sp_dims = list(QD.dims)
                sp_coords = {d: QD.coords[d].values for d in sp_dims}
                if optimoi:
                    sp_coords = _rajaa_koordinaatit(aika_tiedostot, sp_dims, sp_coords)
                _kirjoita_kehykset(aika_tiedostot, output, sp_dims, sp_coords, varnimi='pyörre', attrs={'Qa': Qa, 'Qk': Qk})

                if ominaisuudet and ominaisuus_lista:
                    ominaisuus_lista.sort(key=lambda d: d['aika'])
                    pr.laske_johdetut_ominaisuudet(ominaisuus_lista)
                    omn_pohja = output.replace('.nc', '') + '_ominaisuudet'
                    pr.piirra_ominaisuudet(ominaisuus_lista, omn_pohja, kandidaatit_lista)
            finally:
                for f in frame_files:
                    if os.path.exists(f):
                        os.remove(f)

@cli.command('pyörteet-lkm')
@click.argument('tiedosto', type=click.Path(exists=True))
@click.option('-a', '--aika', default=None, type=int, show_default=True,
              help='Aika-askeleen indeksi (default: kaikki aika-askeleet)')
@click.option('--askel', default=0.1, show_default=True,
              help='Q-kynnysarvon askel')
@click.option('-o', '--output', 'tinimi', default='pyörteet_lkm.png', show_default=True,
              help='Tulostiedoston nimi')
def pyörteet_lkm_komento(tiedosto, aika, askel, tinimi):
    """Laskee ja piirtää pyörteiden lukumäärän Q-kynnysarvon funktiona."""
    import matplotlib.pyplot as plt
    from tqdm import tqdm

    print(f'Lasketaan pyörteiden lukumäärä Q-kynnysarvon funktiona.')
    print(f'  Tiedosto:      {tiedosto}')
    print(f'  Q-askel:       {askel}')
    if aika is not None:
        print(f'  Aika-askel:    indeksi {aika}')
    else:
        print(f'  Aika-askel:    kaikki (keskiarvo)')
    print(f'  Tulostiedosto: {tinimi}')

    with xr.open_dataset(tiedosto, decode_timedelta=False) as ds:
        pr.tarkista_syötetiedosto(ds)
        if aika is not None:
            ds_t = ds.isel(time=aika).compute()
            QQ = Q(ds_t).drop_vars(['xu', 'yv', 'zw_3d'])
            kynnykset, lkm = pr.laske_pyörremäärät(QQ, askel=askel)
            kaikki_lkm = None
        else:
            q_max = max(
                float(Q(ds.isel(time=t).compute(), verbose=False).max())
                for t in tqdm(range(ds.time.size), desc='Etsitään Q-maksimi')
            )
            kynnykset = np.arange(0, q_max, askel)
            kaikki_lkm = []
            for t in tqdm(range(ds.time.size), desc='Lasketaan pyörremäärät'):
                ds_t = ds.isel(time=t).compute()
                QQ = Q(ds_t, verbose=False).drop_vars(['xu', 'yv', 'zw_3d'])
                _, lkm_t = pr.laske_pyörremäärät(QQ, kynnykset=kynnykset)
                kaikki_lkm.append(lkm_t)
            kaikki_lkm = np.array(kaikki_lkm)
            lkm = kaikki_lkm.mean(axis=0)

    fig, ax = plt.subplots()
    if kaikki_lkm is not None:
        lkm_std = kaikki_lkm.std(axis=0)
        ax.fill_between(kynnykset, lkm - lkm_std, lkm + lkm_std, alpha=0.3)
    ax.plot(kynnykset, lkm)
    ax.set_xlabel('Q-kynnysarvo')
    ax.set_ylabel('Pyörteiden lukumäärä')
    ax.set_title('Pyörteiden lukumäärä Q-kynnysarvon funktiona')
    fig.savefig(tinimi, dpi=150)
    plt.close(fig)
    print(f'Kuva tallennettu: {tinimi}')


@cli.command('pyörteet-nopeudet')
@click.argument('tiedosto', type=click.Path(exists=True))
@click.option('-a', '--aika', default=None, type=int, show_default=True,
              help='Aika-askeleen indeksi (default: kaikki aika-askeleet)')
@click.option('-q', '--qa', 'Qa', default=0.5, show_default=True,
              help='Q-kriteerin kynnysarvo')
@click.option('-k', '--qk', 'Qk', default=1, show_default=True,
              help='Pyörteen minimikoko hilapisteinä')
@click.option('-o', '--output', 'tinimi', default='pyörteet_nopeudet_hist', show_default=True,
              help='Tulostiedoston nimen etuliite')
def pyörteet_nopeudet_komento(tiedosto, aika, Qa, Qk, tinimi):
    """Laskee ja piirtää pyörteiden nopeuksien histogrammit."""
    import matplotlib.pyplot as plt
    from tqdm import tqdm

    print(f'Lasketaan pyörteiden nopeuksien histogrammit.')
    print(f'  Tiedosto:      {tiedosto}')
    print(f'  Q-kynnysarvo:  {Qa}')
    print(f'  Minimikoko:    {Qk} hilapistettä')
    if aika is not None:
        print(f'  Aika-askel:    indeksi {aika}')
    else:
        print(f'  Aika-askel:    kaikki')
    print(f'  Tulostiedoston etuliite: {tinimi}')

    with xr.open_dataset(tiedosto, decode_timedelta=False) as ds:
        pr.tarkista_syötetiedosto(ds)
        if aika is not None:
            ds_t = ds.isel(time=aika).compute()
            QQ = Q(ds_t).drop_vars(['xu', 'yv', 'zw_3d'])
            uh_all, uv_all = pr.laske_pyörrenopeudet(ds_t, QQ, Qa=Qa, Qk=Qk)
        else:
            uh_all = np.array([])
            uv_all = np.array([])
            for t in tqdm(range(ds.time.size), desc='Lasketaan pyörrenopeudet'):
                ds_t = ds.isel(time=t).compute()
                QQ = Q(ds_t, verbose=False).drop_vars(['xu', 'yv', 'zw_3d'])
                uh_t, uv_t = pr.laske_pyörrenopeudet(ds_t, QQ, Qa=Qa, Qk=Qk)
                uh_all = np.concatenate([uh_all, uh_t])
                uv_all = np.concatenate([uv_all, uv_t])

    if uh_all.size == 0:
        raise click.ClickException('Ei löytynyt yhtään pyörrettä annetuilla parametreilla.')

    fig, ax = plt.subplots()
    ax.hist(uh_all, bins='auto')
    ax.set_xlabel('Pyörteen vaakanopeus (m/s)')
    ax.set_ylabel('Lukumäärä')
    fig.savefig(f'{tinimi}_uh.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.hist(uv_all, bins='auto')
    ax.set_xlabel('Pyörteen pystynopeus (m/s)')
    ax.set_ylabel('Lukumäärä')
    fig.savefig(f'{tinimi}_uv.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots()
    h = ax.hist2d(uh_all, uv_all, bins=50)
    fig.colorbar(h[3], ax=ax)
    ax.set_xlabel('Pyörteen vaakanopeus (m/s)')
    ax.set_ylabel('Pyörteen pystynopeus (m/s)')
    fig.savefig(f'{tinimi}_2d.png', dpi=150)
    plt.close(fig)

    print(f'Kuvat tallennettu: {tinimi}_uh.png, {tinimi}_uv.png, {tinimi}_2d.png')


if __name__ == '__main__':
    cli()

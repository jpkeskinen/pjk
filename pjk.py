#!/usr/bin/env python3

# Kirjasto Palm-tulosten jälkikäsittelyä varten.

# Jukka-Pekka Keskinen
# 2025–2026

import click
import numpy as np
import xarray as xr

from kentta import Q
from geometria import topo3d, lad3d
from skaalat import zi, wt, ut
import pyörteet as pr


@click.group()
def cli():
    """PJK – PALM-tulosten jälkikäsittelykirjasto."""
    pass


def _ratkaise_tiedostot(pids_tiedosto, data_tiedosto, nest):
    """Palauttaa syötetiedostojen polut pesätunnisteella tai ilman."""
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
    with xr.open_dataset(pids_tiedosto,decode_timedelta=False) as dspids, \
         xr.open_dataset(data_tiedosto,decode_timedelta=False) as dsdata:
        topo3d(dspids, dsdata, tinimi=tinimi)
    print(f'Topografiamaski tallennettu: {tinimi}')


@cli.command('lad3d')
@click.argument('pids_tiedosto', default=None, required=False)
@click.argument('data_tiedosto', default=None, required=False)
@click.option('-n', '--nest', default=None, metavar='TUNNISTE',
              help='Pesän tunniste; käyttää tiedostoja PIDS_STATIC_TUNNISTE ja DATA_3D_NETCDF_TUNNISTE')
@click.option('-o', '--output', 'ladnimi', default='lad.nc', show_default=True,
              help='Tulostiedoston nimi')
def lad3d_komento(pids_tiedosto, data_tiedosto, nest, ladnimi):
    """Luo LAD-maskin PIDS_STATIC- ja 3D-DATA-tiedostojen pohjalta."""
    import xarray as xr
    pids_tiedosto, data_tiedosto = _ratkaise_tiedostot(pids_tiedosto, data_tiedosto, nest)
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
@click.option('-p', '--pyorre', 'pyörre_sija', default=10, show_default=True,
              help='Seurattavan pyörteen kokojärjestysnumero, 1=suurin')
@click.option('-d', '--debug', is_flag=True,
              help='Tallenna välivaiheet tiedostoihin P0.nc–P3.nc')
@click.option('--alue', nargs=6, type=float, default=None, metavar='XMIN XMAX YMIN YMAX ZMIN ZMAX',
              help='Seurattavien pyörteiden hakualue koordinaatteina')
def pyörteet_radat_komento(tiedosto, Qa, Qk, pyörre_sija, debug, alue):
    """Tunnistaa pyörteet Q-kriteerin avulla ja seuraa niiden ratoja ajassa taaksepäin."""
    import os, sys, xarray as xr, numpy as np
    from scipy.ndimage import label
    from dask.diagnostics import ProgressBar

    with xr.open_dataset(tiedosto, decode_timedelta=False, chunks={'time': 1}) as dss:
        pr.tarkista_syötetiedosto(dss)
        ds = dss

        print(f'Aika-askel: {ds.time.isel(time=-1).data - ds.time.isel(time=-2).data:.1f} s')

        with ProgressBar(dt=1.0):
            print('Ladataan viimeinen aika-askel.')
            ds_init = ds.isel(time=-1).compute()
        QD = Q(ds_init).drop_vars(['xu', 'yv', 'zw_3d'])
        Pnk, _ = label(xr.where(QD > Qa, 1, 0))
        Pn, Pl = pr.harvennus(Pnk, Qk)

        if alue is not None:
            # Aluetila: seurataan kaikkia hakualueen pyörteitä
            print('Etsitään pyörteitä hakualueelta.')
            alue_pyörteet = pr.etsi_alueen_pyörteet(Pn, QD, alue)
            print(f'Löydettiin {len(alue_pyörteet)} pyörrettä hakualueelta.')
            if not alue_pyörteet:
                raise click.ClickException('Hakualueelta ei löytynyt pyörteitä.')
            if debug:
                xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).to_netcdf('P0.nc')

            temp_tiedostot = []
            try:
                for rank_idx, pi in enumerate(alue_pyörteet, start=1):
                    Pn_i = Pn.copy()
                    Pn_i[Pn_i != pi] = 0
                    Pn_i[Pn_i == pi] = rank_idx
                    Pxr_init = xr.DataArray(Pn_i, coords=QD.coords, dims=QD.dims).expand_dims('time')

                    frame_files = []
                    try:
                        fn0 = f'_vortex_{rank_idx}_t0.nc'
                        Pxr_init.to_netcdf(fn0)
                        frame_files.append(fn0)

                        Pxr_uusi = Pxr_init.copy()
                        j, jatkuu = 1, True
                        print(f'Seurataan pyörrettä {rank_idx}/{len(alue_pyörteet)}.')
                        while j < ds.time.size and jatkuu:
                            Pxr_uusi = pr.etsi_edellinen(ds, Pxr_uusi, rank_idx, -j,
                                                         Q_koko=int(Qk / 5), debug=debug)
                            if Pxr_uusi is None:
                                jatkuu = False
                            else:
                                fn = f'_vortex_{rank_idx}_t{j}.nc'
                                Pxr_uusi.to_netcdf(fn)
                                frame_files.append(fn)
                                j += 1

                        temp_nimi = f'_vortex_{rank_idx}.nc'
                        lazy = [xr.open_dataarray(f, chunks={}) for f in frame_files]
                        xr.concat(lazy, dim='time').sortby('time').to_netcdf(temp_nimi)
                        for la in lazy:
                            la.close()
                        temp_tiedostot.append(temp_nimi)
                    finally:
                        for f in frame_files:
                            if os.path.exists(f):
                                os.remove(f)

                all_times_set = set()
                for nimi in temp_tiedostot:
                    with xr.open_dataarray(nimi) as da:
                        all_times_set.update(float(t) for t in da.time.values)
                all_times = sorted(all_times_set)

                lazy_arrays = [
                    xr.open_dataarray(nimi).reindex(time=all_times, fill_value=0)
                    for nimi in temp_tiedostot
                ]
                combined = xr.concat(lazy_arrays, dim='vortex').max(dim='vortex')
                combined.to_netcdf('P.nc')
                for la in lazy_arrays:
                    la.close()
            finally:
                for nimi in temp_tiedostot:
                    if os.path.exists(nimi):
                        os.remove(nimi)

        else:
            # Yksittäisen pyörteen tila
            if pyörre_sija < 1:
                raise click.BadParameter('täytyy olla vähintään 1.', param_hint="'-p'")
            if pyörre_sija > Pl:
                raise click.ClickException(
                    f'--pyörre={pyörre_sija}, mutta löytyi vain {Pl} pyörrettä '
                    f'(Qa={Qa}, Qk={Qk}).')
            pilkm = np.zeros(Pl)
            for i in range(1, Pl + 1):
                pilkm[i - 1] = np.count_nonzero(Pn == i)
            pi = np.argmax(pilkm == np.sort(pilkm)[-pyörre_sija]) + 1
            print(f'Valittu pyörre: kokosija {pyörre_sija}/{Pl}, koko {int(pilkm[pi-1])} hilapistettä.')
            if debug:
                xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).to_netcdf('P0.nc')
            Pn[Pn != pi] = 0
            Pxr = xr.DataArray(Pn, coords=QD.coords, dims=QD.dims).expand_dims('time')
            if debug:
                Pxr.to_netcdf('P1.nc')

            frame_files = []
            try:
                fn0 = '_frame_t0.nc'
                Pxr.to_netcdf(fn0)
                frame_files.append(fn0)

                Pxr_uusi = Pxr.copy()
                j, jatkuu = 1, True
                print('Etsitään pyörteitä.')
                while j < ds.time.size and jatkuu:
                    Pxr_uusi = pr.etsi_edellinen(
                        ds, Pxr_uusi, pi, -j, Q_koko=int(Qk / 5), debug=debug)
                    if Pxr_uusi is None:
                        jatkuu = False
                    else:
                        fn = f'_frame_t{j}.nc'
                        Pxr_uusi.to_netcdf(fn)
                        frame_files.append(fn)
                        j += 1

                lazy = [xr.open_dataarray(f, chunks={}) for f in frame_files]
                xr.concat(lazy, dim='time').sortby('time').to_netcdf('P.nc')
                for la in lazy:
                    la.close()
            finally:
                for f in frame_files:
                    if os.path.exists(f):
                        os.remove(f)

if __name__ == '__main__':
    cli()

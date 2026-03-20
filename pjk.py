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
    import sys, xarray as xr, numpy as np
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

            all_trajectories = []
            for rank_idx, pi in enumerate(alue_pyörteet, start=1):
                Pn_i = Pn.copy()
                Pn_i[Pn_i != pi] = 0
                Pn_i[Pn_i == pi] = rank_idx
                Pxr = xr.DataArray(Pn_i, coords=QD.coords, dims=QD.dims).expand_dims('time')

                j, jatkuu = 1, True
                Pxr_uusi = Pxr.copy()
                print(f'Seurataan pyörrettä {rank_idx}/{len(alue_pyörteet)}.')
                while j < ds.time.size and jatkuu:
                    Pxr_uusi = pr.etsi_edellinen(ds, Pxr_uusi, rank_idx, -j,
                                                 Q_koko=int(Qk / 5), debug=debug)
                    if Pxr_uusi is None:
                        jatkuu = False
                    else:
                        Pxr = xr.concat([Pxr_uusi, Pxr], dim='time')
                        Pxr_uusi = Pxr[0].copy()
                        j += 1
                all_trajectories.append(Pxr)

            all_times = sorted({t for pxr in all_trajectories for t in pxr.time.values})
            combined = xr.concat(
                [pxr.reindex(time=all_times, fill_value=0) for pxr in all_trajectories],
                dim='vortex'
            ).max(dim='vortex')
            combined.to_netcdf('P.nc')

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

            j = 1
            jatkuu = True
            Pxr_uusi = Pxr.copy()
            print('Etsitään pyörteitä.')
            while j < ds.time.size and jatkuu:
                Pxr_uusi = pr.etsi_edellinen(
                    ds, Pxr_uusi, pi, -j, Q_koko=int(Qk / 5), debug=debug)
                if Pxr_uusi is None:
                    jatkuu = False
                else:
                    Pxr = xr.concat([Pxr_uusi, Pxr], dim='time')
                    Pxr_uusi = Pxr[0].copy()
                    j += 1

            Pxr.to_netcdf('P.nc')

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

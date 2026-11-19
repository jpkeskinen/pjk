#!/usr/bin/env python3

# Kirjasto Palm-tulosten jälkikäsittelyä varten.

# Jukka-Pekka Keskinen
# 2025–2026

"""Command-line interface and helpers for PALM post-processing."""

import click
import numpy as np
import xarray as xr

from kentta import Q
from geometria import topo3d, lad3d
import pyörteet as pr
import pjk_rata as rata
from pjk_animation.commands import animation


@click.group()
def cli():
    """PJK – PALM-tulosten jälkikäsittelykirjasto."""


cli.add_command(animation)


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


def _tulosta_tila_info(tiedosto, output, Qa, Qk, alue, pyörre_sija):
    """Prints a summary of the selected operation mode and parameters."""
    print('Tunnistetaan pyörteet ja seurataan ratoja ajassa taaksepäin.')
    print(f'  Tiedosto: {tiedosto}  |  Tulostiedosto: {output}')
    print(f'  Q-kynnys: {Qa}  |  Min.koko: {Qk}')
    if alue is not None and pyörre_sija is None:
        xmin, xmax, ymin, ymax, zmin, zmax = alue
        print('  Tila: aluetila')
        print(f'    - Hakualue: x=[{xmin}, {xmax}], y=[{ymin}, {ymax}], z=[{zmin}, {zmax}]')
    elif alue is not None:
        xmin, xmax, ymin, ymax, zmin, zmax = alue
        sija = pyörre_sija if pyörre_sija is not None else 10
        print('  Tila: yksittäinen pyörre')
        print(f'    - Paikallinen kokosija: {sija}')
        print(f'    - Hakualue: x=[{xmin}, {xmax}], y=[{ymin}, {ymax}], z=[{zmin}, {zmax}]')
    else:
        sija = pyörre_sija if pyörre_sija is not None else 10
        print('  Tila: yksittäinen pyörre')
        print(f'    - Globaali kokosija: {sija}')


@cli.command('topo3d')
@click.argument('pids_tiedosto', default=None, required=False)
@click.argument('data_tiedosto', default=None, required=False)
@click.option('-n', '--nest', default=None, metavar='TUNNISTE',
              help='Pesän tunniste; käyttää tiedostoja PIDS_STATIC_TUNNISTE ja '
                   'DATA_3D_NETCDF_TUNNISTE')
@click.option('-o', '--output', 'tinimi', default='topo.nc', show_default=True,
              help='Tulostiedoston nimi')
def topo3d_komento(pids_tiedosto, data_tiedosto, nest, tinimi):
    """Luo topografiamaskin PIDS_STATIC- ja 3D-DATA-tiedostojen pohjalta."""
    pids_tiedosto, data_tiedosto = _ratkaise_tiedostot(pids_tiedosto, data_tiedosto, nest)
    print('Luodaan topografiamaski.')
    print(f'  PIDS-tiedosto: {pids_tiedosto}')
    print(f'  Data-tiedosto: {data_tiedosto}')
    print(f'  Tulostiedosto: {tinimi}')
    with xr.open_dataset(pids_tiedosto, decode_timedelta=False) as dspids, \
         xr.open_dataset(data_tiedosto, decode_timedelta=False) as dsdata:
        topo3d(dspids, dsdata, tinimi=tinimi)
    print(f'Topografiamaski tallennettu: {tinimi}')


@cli.command('lad3d')
@click.argument('pids_tiedosto', default=None, required=False)
@click.argument('data_tiedosto', default=None, required=False)
@click.option('-n', '--nest', default=None, metavar='TUNNISTE',
              help='Sisäkkeen tunniste; käyttää tiedostoja PIDS_STATIC_TUNNISTE ja '
                   'DATA_3D_NETCDF_TUNNISTE')
@click.option('-o', '--output', 'ladnimi', default='lad.nc', show_default=True,
              help='Tulostiedoston nimi')
def lad3d_komento(pids_tiedosto, data_tiedosto, nest, ladnimi):
    """Luo LAD-maskin PIDS_STATIC- ja 3D-DATA-tiedostojen pohjalta."""
    pids_tiedosto, data_tiedosto = _ratkaise_tiedostot(pids_tiedosto, data_tiedosto, nest)
    print('Luodaan LAD-maski.')
    print(f'  PIDS-tiedosto: {pids_tiedosto}')
    print(f'  Data-tiedosto: {data_tiedosto}')
    print(f'  Tulostiedosto: {ladnimi}')
    with xr.open_dataset(pids_tiedosto, decode_timedelta=False) as dspids, \
         xr.open_dataset(data_tiedosto, decode_timedelta=False) as dsdata:
        lad3d(dspids, dsdata, ladnimi=ladnimi)
    print(f'LAD-maskki tallennettu: {ladnimi}')


@cli.command('pyörteet-radat')
@click.argument('tiedosto', type=click.Path(exists=True))
@click.option('-q', '--qa', 'Qa', default=0.5, show_default=True,
              help='Q-kriteerin kynnysarvo')
@click.option('-k', '--qk', 'Qk', default=100, show_default=True,
              help='Pyörteen minimikoko hilapisteinä')
@click.option('-p', '--pyorre', 'pyörre_sija', default=None, type=int,
              help='Seurattavan pyörteen kokojärjestysnumero, 1=suurin '
                   '(oletus: 10; --alue-tilassa: paikallinen järjestys)')
@click.option('-d', '--debug', is_flag=True,
              help='Tulosta lisätietoja pyörteiden tunnistuksesta ja seurannasta')
@click.option('--alue', nargs=6, type=float, default=None,
              metavar='XMIN XMAX YMIN YMAX ZMIN ZMAX',
              help='Seurattavien pyörteiden hakualue koordinaatteina')
@click.option('-o', '--output', 'output', default='pyörteet.nc', show_default=True,
              help='Tulostiedoston nimi')
@click.option('-m', '--ominaisuudet', is_flag=True,
              help='Laske ja piirrä pyörteen geometriset ominaisuudet ajassa '
                   '(vain -p-tilassa).')
@click.option('-O', '--optimoi', is_flag=True,
              help='Tuota pienempi tulostiedosto rajaamalla netCDF pyörteiden '
                   'ratojen pienimpään rajaavaan alueeseen.')
@click.option('-w', '--painot', nargs=4, type=float, default=(1.0, 1.0, 1.0, 1.0),
              show_default=True, metavar='W_ET W_VOL W_KE W_VORT',
              help='Painokertoimet kandidaattien pisteytyksessä: etäisyys, '
                   'tilavuus, kineettinen energia, pyörteysmagnituudi.')
def pyörteet_radat_komento(tiedosto, Qa, Qk, pyörre_sija, debug, alue,
                           output, ominaisuudet, optimoi, painot):
    """Identifies vortices using Q-criterion and tracks their backward trajectories in time.

    OPERATION MODES:

    1. SINGLE VORTEX MODE (default): tracks a single vortex by global size rank.
       Use -p N to select the N-th largest vortex (default rank 10).

    2. LOCAL AREA MODE (--alue, no -p): tracks all vortices within a 3D bounding box.

    3. LOCAL VORTEX MODE (--alue and -p): single vortex selected by local size rank.

    ALGORITHM: backward prediction-and-matching (see pr.etsi_edellinen for details).

    PARAMETERS:
    - Qa: Q-criterion threshold; lower = more vortices
    - Qk: Minimum vortex size; excludes noise/small structures
    - -w: Weighting for candidate matching (distance, volume, energy, vorticity)
    """
    from scipy.ndimage import label  # lazy: avoids slow import at startup

    if ominaisuudet and alue is not None and pyörre_sija is None:
        raise click.UsageError(
            '--ominaisuudet toimii vain yksittäisen pyörteen tilassa '
            '(ilman --alue tai --alue -p yhdistelmällä).'
        )
    _tulosta_tila_info(tiedosto, output, Qa, Qk, alue, pyörre_sija)

    with xr.open_dataset(tiedosto, decode_timedelta=False, chunks={'time': 1}) as ds:
        pr.tarkista_syötetiedosto(ds)
        print(f'  Aika-askel: {ds.time.isel(time=-1).data - ds.time.isel(time=-2).data:.1f} s')
        ds_init = ds.isel(time=-1).compute()
        QD  = Q(ds_init).drop_vars(['xu', 'yv', 'zw_3d'])
        Pnk, _ = label(xr.where(QD > Qa, 1, 0))
        Pn, Pl  = pr.harvennus(Pnk, Qk)

        if alue is not None and pyörre_sija is None:
            # --- Area mode: track all vortices within the bounding box ---
            print('Etsitään pyörteitä hakualueelta.')
            alue_pyörteet = pr.etsi_alueen_pyörteet(Pn, QD, alue)
            print(f'Löydettiin {len(alue_pyörteet)} pyörrettä hakualueelta.')
            if not alue_pyörteet:
                raise click.ClickException('Hakualueelta ei löytynyt pyörteitä.')
            rata.seuraa_alue_pyörteet(
                ds, Pn, QD, alue_pyörteet, output, Qa, Qk, debug, optimoi, painot,
            )
        else:
            # --- Single vortex mode ---
            if pyörre_sija is None:
                pyörre_sija = 10
            if pyörre_sija < 1:
                raise click.BadParameter('täytyy olla vähintään 1.', param_hint="'-p'")
            try:
                if alue is not None:
                    print('Etsitään pyörteitä hakualueelta.')
                    pi, pikoko = rata.valitse_pyörre_alue(Pn, QD, alue, pyörre_sija)
                    alue_koko  = len(pr.etsi_alueen_pyörteet(Pn, QD, alue))
                    print(
                        f'Valittu pyörre: hakualueen kokosija {pyörre_sija}/{alue_koko},'
                        f' koko {pikoko} hp'
                    )
                else:
                    pi, pikoko = rata.valitse_pyörre_globaali(Pn, Pl, pyörre_sija)
                    print(f'Valittu pyörre: kokosija {pyörre_sija}/{Pl}, koko {pikoko} hp')
            except ValueError as exc:
                raise click.ClickException(str(exc)) from exc
            rata.seuraa_yksi_pyörre(
                ds, Pn, QD, pi, output, Qa, Qk, debug, ominaisuudet, optimoi, painot,
            )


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

    print('Lasketaan pyörteiden lukumäärä Q-kynnysarvon funktiona.')
    print(f'  Tiedosto:      {tiedosto}')
    print(f'  Q-askel:       {askel}')
    if aika is not None:
        print(f'  Aika-askel:    indeksi {aika}')
    else:
        print('  Aika-askel:    kaikki (keskiarvo)')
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
@click.option('-o', '--output', 'tinimi', default='pyörteet_nopeudet_hist',
              show_default=True, help='Tulostiedoston nimen etuliite')
def pyörteet_nopeudet_komento(tiedosto, aika, Qa, Qk, tinimi):
    """Laskee ja piirtää pyörteiden nopeuksien histogrammit."""
    import matplotlib.pyplot as plt
    from tqdm import tqdm

    print('Lasketaan pyörteiden nopeuksien histogrammit.')
    print(f'  Tiedosto:      {tiedosto}')
    print(f'  Q-kynnysarvo:  {Qa}')
    print(f'  Minimikoko:    {Qk} hilapistettä')
    if aika is not None:
        print(f'  Aika-askel:    indeksi {aika}')
    else:
        print('  Aika-askel:    kaikki')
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

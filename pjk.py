#!/usr/bin/env python3

# Kirjasto Palm-tulosten jälkikäsittelyä varten.

# Jukka-Pekka Keskinen
# 2025–2026

import click
import numpy as np
import xarray as xr

def Q(ds):
    '''Laskee Palm-kentästä Q-kriteerin.'''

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
    
def topo3d(dspids, dsdata, tinimi=None):
    '''Luo topografiamaskin netCDF-muodossa PIDS_STATIC-tiedoston ja
    annetun 3D-DATA-tiedoston pohjalta.

    Args:
        dpidss: xarray Dataset, joka sisältää PIDS_STATIC-tiedoston datan.
        dsdata: xarray Dataset, joka sisältää 3D-DATA-tiedoston datan.
        tinimi: Topografiatiedoston nimi. Tallennetaan, jos määritetty.

    Returns:
        topo: xarray DataArray, joka sisältää topografiamaskin.

    '''
    
    # Interpoloidaan vaaktaso
    th = (dspids['zt'] - dspids['zt'].min()).interp(
        x=dsdata.x,y=dsdata.y,method='nearest',kwargs={'fill_value':'extrapolate'})

    # Lasketaan tarvittavan pystyakselin korkeus
    tz = dsdata.zu_3d[dsdata.zu_3d<(dspids['zt'].max()-dspids['zt'].min())]
    
    topo = (th < tz).astype('float32').transpose('zu_3d', 'y', 'x').rename('topo')

    if tinimi is not None:
        topo.to_netcdf(tinimi)
    
    return topo
    
def lad3d(dspids, dsdata, ladnimi=None):
    '''Luo LAD-maskin netCDF-muodossa PIDS_STATIC-tiedoston ja
    annetun 3D-DATA-tiedoston pohjalta.

    Args:
        dpidss: xarray Dataset, joka sisältää PIDS_STATIC-tiedoston datan.
        dsdata: xarray Dataset, joka sisältää 3D-DATA-tiedoston datan.
        ladnimi: LAD-tiedoston nimi. Tallennetaan, jos määritetty.

    Returns:
        lad: xarray DataArray, joka sisältää LAD-maskin.
    '''

    # Lasketaan maastonkorkeus suhteessa alimpaan kohtaan.
    mk = dspids['zt'] - dspids['zt'].min()
    
    # Luodaan korkeampi pystyakseli
    tz = dsdata.zu_3d[ dsdata.zu_3d
                       < (mk.max()+dspids['zlad'].max())]
    
    # Interpoloidaan uuteen koordinaatistoon
    lad = dspids['lad'].interp(
        x=dsdata.x,y=dsdata.y,zlad=tz,method='nearest',kwargs={'fill_value':0.0}
    ).drop_vars('zlad')

    lad_np = lad.values                        # (nz, ny, nx)
    zu_np  = lad.zu_3d.values                  # (nz,)
    mk_np  = mk.interp(x=lad.x, y=lad.y,
                       method='nearest',
                       kwargs={'fill_value': 'extrapolate'}).values  # (nx, ny)

    # Shift amounts: for each (x, y) find the z-index closest to terrain height
    shifts = np.abs(zu_np[np.newaxis, np.newaxis, :] -
                    mk_np[:, :, np.newaxis]).argmin(axis=2)  # (nx, ny)

    nz, ny, nx = lad_np.shape

    # Build source index array: src_k[k, j, i] = k - shifts[i, j]
    k_idx    = np.arange(nz)[:, np.newaxis, np.newaxis]   # (nz,  1,  1)
    shifts_T = shifts.T[np.newaxis, :, :]                  # ( 1, ny, nx)
    src_k    = k_idx - shifts_T                            # (nz, ny, nx)

    valid      = src_k >= 0
    src_k_clip = np.clip(src_k, 0, nz - 1)

    # Gather and zero-fill using advanced indexing
    ny_idx = np.arange(ny)[np.newaxis, :, np.newaxis]     # ( 1, ny,  1)
    nx_idx = np.arange(nx)[np.newaxis, np.newaxis, :]     # ( 1,  1, nx)
    lad_np = np.where(valid, lad_np[src_k_clip, ny_idx, nx_idx], 0.0)

    lad = xr.DataArray(lad_np, coords=lad.coords, dims=lad.dims).rename('lad')

    if ladnimi is not None:
        lad.to_netcdf(ladnimi)
    
    return lad    

def zi(dspr,aika=-1):
    '''Laskee Palmin profiilidatasta inversiokorkeuden ja sen
    indeksin.'''
    zii = dspr['wtheta'].isel(time=aika).argmin().data
    return dspr.zwtheta[zii].data, zii

def wt(dspr,aika=-1,zii=None):
    '''Laskee Palmin profiilidatasta w_*:n eli konvektiivisen
    nopesskaalan eli Deardorffin nopesskaalan.'''

    if zii is None:
        zi, zii = zi(dspr,aika=aika)
    else:
        zi = zi(dspr,aika=aika)[0]

    return np.cbrt(zi*dspr['wtheta'].isel(
        {'time':aika,'zwtheta':zii}).data*9.81/dspr['theta'].isel(
            time=aika,ztheta=zii).data)

def ut(dspr,aika=-1,zii=None):
    '''Laskee Palmin profiilidatasta u_*:n eli kitkanopeuden.'''

    if zii is None:
        zi, zii = zi(dspr,aika=aika)
    else:
        zi = zi(dspr,aika=aika)[0]

    return np.sqrt(-dspr['wu'].isel({'time':aika,'zwtheta':zii}).data)

def Retr(ds):
    '''Laskee Palm-kentästä Reynoldsin jännitystermien
    kuljetustermit. Tässä oletetaan, että Taylorin hypoteesi pätee
    vaakasuunnassa.

    ds: xarray Dataset, joka sisältää Palm-kentän datan.

    '''
    # Turbulentit kuljetustermit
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
    import sys, xarray as xr, numpy as np
    from scipy.ndimage import label
    from dask.diagnostics import ProgressBar
    import pyörteet_radat as pr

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

if __name__ == '__main__':
    cli()
                     

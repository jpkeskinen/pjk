# PJK – PALM-jälkikäsittelijä

Yksinkertainen python-kirjasto [PALM-mallin](https://palm.muk.uni-hannover.de/) tulosten jälkikäsittelyyn. Kirjasto tarjoaa komentorivityökalun sekä Python-rajapinnan tuulikenttien analysointiin, pyörteiden tunnistukseen ja -seurantaan sekä rajakerrosparametrien laskentaan.

## Ominaisuudet

- **Geometria** – topografiamaskin ja LAD-maskin (lehtialaatiheys) luonti PIDS\_STATIC- ja 3D-DATA-tiedostoista
- **Kentät** – Q-kriteerin ja Reynoldsin jännitystermien kuljetustermien laskenta
- **Rajakerroskaalat** – inversiokorkeuden (*zᵢ*), konvektiivisen nopeusskalan (*w\**) ja kitkanopeuden (*u\**) laskenta
- **Pyörretunnistus ja -seuranta** – Q-kriteerin mukainen pyörretunnistus, koko suodatus, taaksepäin aikaan etenevä ratajäljitys sekä geometristen ominaisuuksien analyysi
- **Animaatiot** – PALM 24.04:n `kc_s1`- ja `kc_s2`-skalaarien visualisointi Roihulla: pilotti, tuotantoajo, renderöinti ja MP4-videon tarkistus

## Asennus

Kloonaa repositorio ja aja komennot suoraan `pjk.py`-skriptin kautta:

```bash
git clone <repo-url>
cd pjk
python pjk.py --help
```

## Käyttö

### Komentorivi

```
python pjk.py [KOMENTO] [ASETUKSET]
```

| Komento | Kuvaus |
|---|---|
| `topo3d` | Luo topografiamaskin PIDS\_STATIC- ja DATA\_3D-tiedostoista |
| `lad3d` | Luo LAD-maskin PIDS\_STATIC- ja DATA\_3D-tiedostoista |
| `pyörteet-radat` | Tunnistaa pyörteet Q-kriteerillä ja jäljittää radat taaksepäin ajassa |
| `pyörteet-lkm` | Laskee ja piirtää pyörteiden lukumäärän Q-kynnyksen funktiona |
| `pyörteet-nopeudet` | Laskee ja piirtää histogrammit pyörteiden vaaka- ja pystynopeuksista |
| `animation` | Suunnittelee ja hallitsee Roihun animaatioajoja sekä tarkistaa valmiit videot |

#### Esimerkkejä

```bash
# Pyörteiden rata-analyysi: suurin pyörre, pyörteen ominaisuuksien tulostaminen
python pjk.py pyörteet-radat data.nc --ominaisuudet

# Kaikki pyörteet tietyllä alueella
python pjk.py pyörteet-radat data.nc --alue x0 x1 y0 y1

# Pyörteiden lukumäärä Q-arvon funktiona
python pjk.py pyörteet-lkm data.nc
```

#### Animaatiot

```bash
python3 pjk.py animation --help
python3 pjk.py animation plan "$RUN" --profile "$PROFILE"
```

`plan` kirjoittaa tarkistettavan suunnitelman, mutta ei lähetä Slurm-töitä.
Työn lähetys ja jatkaminen vaativat suunnitelman hyväksyntätunnisteen.
Katso [Roihu-ohjeesta](pjk_animation/README.md) profiilin valmistelu, pilotin
tarkistus, olemassa olevan NetCDF-tiedoston renderöinti ja videon tarkistus.
Animaatiotyönkulku ei vielä lue PJK:n pyörreseurannan tuloksia.

### Python-rajapinta

```python
import xarray as xr
from kentta import Q
from geometria import topo3d, lad3d
from skaalat import zi, wt, ut
import pyörteet as pr

ds = xr.open_dataset('data.nc')
q = Q(ds)          # Q-kriteeri
```

## Moduulit

| Moduuli | Sisältö |
|---|---|
| `pjk.py` | CLI-sisäänkäynti (Click) |
| `geometria.py` | `topo3d`, `lad3d` |
| `kentta.py` | `Q`, `vorticity`, `Retr` |
| `skaalat.py` | `zi`, `wt`, `ut` |
| `pyörteet.py` | Pyörretunnistus ja rata-analyysi |

## Tekijä

Jukka-Pekka Keskinen, 2025–2026

## Lisenssi

MIT – katso [LICENSE](LICENSE)

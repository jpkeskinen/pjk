# PJK – PALM-tulosten jälkikäsittelykirjasto

Python-kirjasto [PALM-mallin](https://palm.muk.uni-hannover.de/) (Parallelised Large-eddy simulation Model) tulosten jälkikäsittelyyn. Kirjasto tarjoaa komentorivityökalun sekä Python-rajapinnan tuulikenttien analysointiin, pyörteiden tunnistukseen ja -seurantaan sekä rajakerrosparametrien laskentaan.

## Ominaisuudet

- **Staattinen geometria** – topografiamaskin ja LAD-maskin (lehtialaatiheys) luonti PIDS\_STATIC- ja 3D-DATA-tiedostoista
- **Kenttäanalyysi** – Q-kriteerin ja Reynoldsin jännitystermien kuljetustermien laskenta
- **Rajakerroskaalat** – inversiokorkeuden (*zᵢ*), konvektiivisen nopeusskalan (*w\**) ja kitkanopeuden (*u\**) laskenta
- **Pyörretunnistus ja -seuranta** – Q-kriteerin mukainen pyörretunnistus, koko suodatus, taaksepäin aikaan etenevä ratajäljitys sekä geometristen ominaisuuksien analyysi

## Asennus

```bash
pip install numpy xarray scipy matplotlib netCDF4 click
```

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

#### Esimerkkejä

```bash
# Pyörteiden rata-analyysi: suurin pyörre, geometriset ominaisuudet mukaan
python pjk.py pyörteet-radat data.nc --ominaisuudet

# Kaikki pyörteet tietyllä alueella
python pjk.py pyörteet-radat data.nc --alue x0 x1 y0 y1

# Pyörteiden lukumäärä Q-kynnyksen funktiona
python pjk.py pyörteet-lkm data.nc
```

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

## Testitiedostot

| Tiedosto | Kuvaus |
|---|---|
| `D_N02_pieni.nc` | Pelkät nopeudet (u, v, w), useita aika-askelia – pyörreseuranta |
| `D_mini.nc` | Täysi PALM 3D-ulostulo, yksi aika-askel |
| `P_mini.nc` | PIDS\_STATIC, vastaa `D_mini.nc`-tiedoston alue |

## Tekijä

Jukka-Pekka Keskinen, 2025–2026

## Lisenssi

MIT – katso [LICENSE](LICENSE)

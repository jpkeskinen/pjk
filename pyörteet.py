#!/usr/bin/env python3
# ============================================================================
# PYÖRTEIDEN TUNNISTUS JA RATA-ANALYYSI Q-KRITEERIN AVULLA
# ============================================================================
# Moduuli: pyörteet.py  –  yhteensopivuuden uudelleenvientitiedosto
# Tekijä: Jukka-Pekka Keskinen  |  2026
#
# Actual logic is split across focused submodules:
#   pyörteet_tunnistus    – detection, counting, input validation
#   pyörteet_seuranta     – backward tracking / prediction-matching
#   pyörteet_ominaisuudet – geometry, physical properties, plotting
#
# All public names from those submodules are re-exported here so that
# existing code using "import pyörteet" or "from pyörteet import ..."
# continues to work without modification.
# ============================================================================
"""Identify, track, and analyze vortices in PALM simulation data."""

# pylint: disable=unused-import  # all imports are intentional re-exports
from pyörteet_tunnistus import (
    PAKOLLISET_MUUTTUJAT,
    PAKOLLISET_KOORDINAATIT,
    tarkista_syötetiedosto,
    harvennus,
    laske_pyörremäärät,
    laske_pyörrenopeudet,
    etsi_alueen_pyörteet,
)
from pyörteet_seuranta import (
    EnnusteTulos,
    sijainti_ja_nopeus,
    etsi_edellinen,
)
from pyörteet_ominaisuudet import (
    Ominaisuus,
    OMINAISUUDET,
    laske_tilavuus,
    laske_pituus,
    laske_paksuus,
    laske_kaarevuus,
    laske_kineettinen_energia,
    laske_pyörteysmagnituudi,
    laske_helisiteetti,
    laske_apu_ominaisuudet,
    laske_pyörteen_ominaisuudet,
    laske_johdetut_ominaisuudet,
    piirra_ominaisuudet,
)
# pylint: enable=unused-import

__all__ = [
    # Detection/counting
    'PAKOLLISET_MUUTTUJAT', 'PAKOLLISET_KOORDINAATIT',
    'tarkista_syötetiedosto', 'harvennus',
    'laske_pyörremäärät', 'laske_pyörrenopeudet', 'etsi_alueen_pyörteet',
    # Tracking
    'EnnusteTulos', 'sijainti_ja_nopeus', 'etsi_edellinen',
    # Properties/plotting
    'Ominaisuus', 'OMINAISUUDET',
    'laske_tilavuus', 'laske_pituus', 'laske_paksuus', 'laske_kaarevuus',
    'laske_kineettinen_energia', 'laske_pyörteysmagnituudi', 'laske_helisiteetti',
    'laske_apu_ominaisuudet', 'laske_pyörteen_ominaisuudet',
    'laske_johdetut_ominaisuudet', 'piirra_ominaisuudet',
]

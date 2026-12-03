"""Normalizacija osvjetljenja i boje prije segmentacije.

Slika je numpy niz RGB, tip uint8, oblik (visina, širina, 3).
"""

from __future__ import annotations

import numpy as np


def boja_pozadine(slika: np.ndarray, sirina_ruba: int = 5) -> np.ndarray:
    """Medijan boje piksela sa rubova slike (tamo je skoro uvijek pozadina)."""
    r = sirina_ruba
    okvir = np.concatenate(
        [
            slika[:r].reshape(-1, 3),
            slika[-r:].reshape(-1, 3),
            slika[:, :r].reshape(-1, 3),
            slika[:, -r:].reshape(-1, 3),
        ]
    )
    return np.median(okvir, axis=0)


def balans_prema_pozadini(
    slika: np.ndarray,
    referenca,
    sirina_ruba: int = 5,
    min_faktor: float = 0.7,
    max_faktor: float = 1.4,
) -> np.ndarray:
    """Pomnoži svaki kanal tako da pozadina dobije referentnu boju.

    Faktor je ograničen na [min_faktor, max_faktor], za slučaj da pčela prekrije rub
    slike, pa je boja pozadine pogrešno izmjerena.
    """
    pozadina = boja_pozadine(slika, sirina_ruba)
    faktor = np.clip(np.asarray(referenca) / pozadina, min_faktor, max_faktor)

    ispravljena = slika * faktor
    return np.clip(ispravljena, 0, 255).astype(np.uint8)

"""Normalizacija osvjetljenja i boje prije segmentacije.

Slika je numpy niz RGB, tip uint8, oblik (visina, širina, 3).
"""

from __future__ import annotations

import cv2
import numpy as np
import yaml
from varoa.konfiguracija import KORIJEN_REPOA


def boja_pozadine(slika: np.ndarray, sirina_ruba: int = 5) -> np.ndarray:
    """Boja pozadine kao medijan piksela sa rubova slike (tamo je skoro uvijek pozadina).

    Ulaz:
        slika: RGB, uint8, oblik (visina, širina, 3).
        sirina_ruba: koliko piksela sa svake strane se uzima.
    Izlaz:
        niz od 3 broja: R, G, B pozadine.
    """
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

    Ulaz:
        slika: RGB, uint8, oblik (visina, širina, 3).
        referenca: ciljna boja pozadine [R, G, B].
        sirina_ruba: px sa svake strane za mjerenje pozadine.
        min_faktor, max_faktor: granice korekcije.
    Izlaz:
        nova slika istog oblika, uint8.
    """
    pozadina = boja_pozadine(slika, sirina_ruba)
    faktor = np.clip(np.asarray(referenca) / pozadina, min_faktor, max_faktor)

    ispravljena = slika * faktor
    return np.clip(ispravljena, 0, 255).astype(np.uint8)


def ukloni_sum(slika: np.ndarray, filter: str = "bilateral", velicina: int = 5) -> np.ndarray:
    """Uklanjanje šuma prije CLAHE-a, da se šum ne pojača zajedno sa kontrastom.

    Ulaz:
        slika: RGB, uint8.
        filter: "median" ili "bilateral".
        velicina: veličina susjedstva u px (neparan broj).
    Izlaz:
        filtrirana slika istog oblika.
    Greške:
        ValueError za nepoznat filter.
    """
    if filter == "median":
        return cv2.medianBlur(slika, velicina)
    if filter == "bilateral":
        return cv2.bilateralFilter(slika, velicina, 50, 50)
    raise ValueError(f"Nepoznat filter: {filter!r}. Dozvoljeno: median, bilateral.")


def izjednaci_svjetlinu(slika: np.ndarray, clip: float = 2.0, mreza: int = 8) -> np.ndarray:
    """CLAHE samo na kanalu svjetline (V u HSV), pa se nijansa boje ne mijenja.

    Ulaz:
        slika: RGB, uint8.
        clip: koliko se kontrast smije pojačati.
        mreza: slika se dijeli na mreža × mreža polja.
    Izlaz:
        slika istog oblika, RGB, uint8.
    """
    hsv = cv2.cvtColor(slika, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)  # tri posebna kanala

    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(mreza, mreza))
    v = clahe.apply(v)  # 1) primijeni CLAHE na v

    hsv = cv2.merge([h, s, v])  # spoji nazad, sa novim v
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)  # 2) HSV nazad u RGB


def ucitaj_postavke(fajl=None) -> dict:
    """Učitaj parametre klasične obrade.

    Ulaz:
        fajl: putanja do YAML fajla; bez nje configs/klasicno.yaml.
    Izlaz:
        rječnik sa sekcijama (npr. "normalizacija").
    """
    fajl = fajl or KORIJEN_REPOA / "configs" / "klasicno.yaml"
    with open(fajl, encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalizuj(slika: np.ndarray, p: dict) -> np.ndarray:
    """Balans boje prema pozadini → uklanjanje šuma → CLAHE na svjetlini.

    Ulaz:
        slika: RGB, uint8, oblik (visina, širina, 3).
        p: sekcija "normalizacija" iz configs/klasicno.yaml (vidi ucitaj_postavke).
    Izlaz:
        normalizovana slika istog oblika, uint8.
    """
    slika = balans_prema_pozadini(slika, p["referenca_pozadine"], p["sirina_ruba"], p["min_faktor"], p["max_faktor"])
    slika = ukloni_sum(slika, p["filter"], p["filter_velicina"])
    slika = izjednaci_svjetlinu(slika, p["clahe_clip"], p["clahe_mreza"])
    return slika

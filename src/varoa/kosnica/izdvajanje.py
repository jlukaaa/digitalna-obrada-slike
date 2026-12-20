"""Izdvajanje pčela iz jedne slike košnice (#100).

Pčele su tamnije od drvene pozadine. Pozadina se procjenjuje morfološkim zatvaranjem
(tamne pčele "nestanu"), a maska pčela je tamo gdje je slika relativno tamnija od pozadine.
Osnova: arhiva v0.2 (tag ``arhiva-klasicna-obrada``, ``izdvajanje.py``).

Slika je numpy niz RGB, uint8, oblik (visina, širina, 3).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from varoa.konfiguracija import KORIJEN_REPOA

FAJL_POSTAVKI = KORIJEN_REPOA / "configs" / "kosnica.yaml"


def ucitaj_postavke(fajl: Path | None = None) -> dict:
    with open(fajl or FAJL_POSTAVKI, encoding="utf-8") as f:
        return yaml.safe_load(f)


def disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def pozadina(siva: np.ndarray, r: int) -> np.ndarray:
    """Morfološko zatvaranje diskom radijusa r: tamni objekti uži od 2r nestanu, ostaje drvo.

    Radi se na 4x manjoj slici (pozadina je glatka), pa je mnogo brže.
    """
    mala = cv2.resize(siva, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    mala = cv2.morphologyEx(mala, cv2.MORPH_CLOSE, disk(max(1, round(r / 4))))
    return cv2.resize(mala, (siva.shape[1], siva.shape[0]), interpolation=cv2.INTER_LINEAR)


def popuni_rupe(maska: np.ndarray) -> np.ndarray:
    """Popuni rupe u mrljama (npr. svijetla krila unutar tijela) – samo vanjske konture, ispunjene."""
    konture, _ = cv2.findContours(maska.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    puna = np.zeros(maska.shape, np.uint8)
    cv2.drawContours(puna, konture, -1, 1, thickness=cv2.FILLED)
    return puna > 0


def mapa_tamnjenja(slika: np.ndarray, postavke: dict) -> tuple[np.ndarray, np.ndarray]:
    """Radna (smanjena) slika i relativno potamnjenje u odnosu na pozadinu (0 = kao drvo)."""
    s = postavke["radna_skala"]
    duzina = postavke["duzina_pcele"] * s                  # dužina pčele u px radne slike
    mala = cv2.resize(slika, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    siva = cv2.cvtColor(mala, cv2.COLOR_RGB2GRAY).astype(np.float32)
    poz = pozadina(siva, round(0.35 * duzina))             # 0,35 × dužina ≈ širina pčele
    return mala, (poz - siva) / np.maximum(poz, 1)


def maska_pcela(slika: np.ndarray, postavke: dict) -> np.ndarray:
    """Binarna maska pčela na RADNOJ (smanjenoj) slici."""
    _, tamnjenje = mapa_tamnjenja(slika, postavke)
    duzina = postavke["duzina_pcele"] * postavke["radna_skala"]
    tamnjenje = cv2.GaussianBlur(tamnjenje, (0, 0), sigmaX=postavke["udio_sigme"] * duzina)
    maska = histereza(tamnjenje, postavke["prag_nizak"], postavke["prag_visok"])

    duzina = postavke["duzina_pcele"] * postavke["radna_skala"]
    r = max(1, round(postavke["udio_debljine_noge"] * duzina))
    m8 = maska.astype(np.uint8)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, disk(r))          # 1) spoji pruge iste pčele
    m8 = popuni_rupe(m8).astype(np.uint8)                        # 2) puna silueta (pruge, krila)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, disk(r))           # 3) ukloni noge i antene
    return m8 > 0

def histereza(tamnjenje: np.ndarray, nizak: float, visok: float) -> np.ndarray:
    """Maska iznad niskog praga, ali samo povezane mrlje koje negdje prelaze visok prag."""
    _, oznake = cv2.connectedComponents((tamnjenje > nizak).astype(np.uint8), connectivity=8)
    jake = np.unique(oznake[tamnjenje > visok])
    jake = jake[jake > 0]                          # 0 je pozadina
    return np.isin(oznake, jake)

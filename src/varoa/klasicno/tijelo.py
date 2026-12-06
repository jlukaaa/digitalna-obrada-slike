"""Maska tijela pčele: tijelo bijelo (255), sve ostalo crno (0).

Ulaz je slika nakon normalizuj(), pa je pozadina skoro tačno referentne boje.
Noge i antene se uklanjaju, jer varoa sjedi na grudima i zatku.
"""

from __future__ import annotations

import cv2
import numpy as np


def udaljenost_od_pozadine(slika: np.ndarray, referenca) -> np.ndarray:
    """Koliko se svaki piksel razlikuje od boje pozadine (Euklidska udaljenost u RGB).

    Ulaz:
        slika: RGB, uint8, normalizovana.
        referenca: boja pozadine [R, G, B].
    Izlaz:
        siva slika uint8: pozadina tamna, pčela svijetla.
    """

    razlika = slika.astype(float) - np.asarray(referenca, dtype=float)    # za svaki piksel: R, G, B razlika od pozadine
    udaljenost = np.linalg.norm(razlika, axis=2)                  # jedna brojka po pikselu: koliko je "daleko"
    return np.clip(udaljenost, 0, 255).astype(np.uint8)


def _element(velicina: int) -> np.ndarray:
    """Eliptični strukturni element velicina × velicina."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (velicina, velicina))

def maska_tijela(
    slika: np.ndarray,
    referenca,
    otvaranje: int = 3,
    zatvaranje: int = 15,
    uklanjanje_nogu: int = 21,
    min_udio_dijela: float = 0.2,
) -> np.ndarray:
    """Otsu prag na udaljenosti od pozadine → morfologija → tijelo bez nogu i antena.

    Ulaz:
        slika: RGB, uint8, normalizovana.
        referenca: boja pozadine [R, G, B].
        otvaranje, zatvaranje, uklanjanje_nogu: veličine elemenata u px.
        min_udio_dijela: dijelovi manji od ovog udjela najvećeg se odbacuju.
    Izlaz:
        maska uint8, oblik (visina, širina): 255 tijelo, 0 ostalo.
        Ako ništa nije nađeno, cijela maska je 0.
    """
    udaljenost = udaljenost_od_pozadine(slika, referenca)

    _, maska = cv2.threshold(udaljenost, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    maska = cv2.morphologyEx(maska, cv2.MORPH_OPEN, _element(otvaranje))
    maska = cv2.morphologyEx(maska, cv2.MORPH_CLOSE, _element(zatvaranje))

    konture, _ = cv2.findContours(maska, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not konture:
        return np.zeros_like(maska)

    najveca = max(konture, key=cv2.contourArea)
    tijelo = np.zeros_like(maska)
    cv2.drawContours(tijelo, [najveca], -1, 255, thickness=cv2.FILLED)

    tijelo = cv2.morphologyEx(tijelo, cv2.MORPH_OPEN, _element(uklanjanje_nogu))

    dijelovi, _ = cv2.findContours(tijelo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not dijelovi:
        return np.zeros_like(maska)

    najveci = max(cv2.contourArea(d) for d in dijelovi)
    veliki = [d for d in dijelovi if cv2.contourArea(d) >= min_udio_dijela * najveci]
    rezultat = np.zeros_like(maska)
    cv2.drawContours(rezultat, veliki, -1, 255, thickness=cv2.FILLED)
    return rezultat

def udio_tijela(maska: np.ndarray) -> float:
    """Koliki dio slike zauzima tijelo.

    Ulaz:
        maska: iz maska_tijela (255 tijelo, 0 ostalo).
    Izlaz:
        broj od 0 do 1.
    """
    return float((maska > 0).mean())

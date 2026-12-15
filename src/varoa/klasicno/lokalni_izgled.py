"""Lokalni izgled grinje (#90): black-hat, LoG, Lab, watershed.

Grinja i lažne mrlje na tijelu imaju istu boju, a mrlja grinje u maski boje nije okrugla (#54).
Grinja se ipak razlikuje lokalnim izgledom: mala, kompaktna, tamna ovalna mrlja sa jasnim rubom,
dok su lažne mrlje dijelovi većih tamnih površina, pruga i dlačica. Ovdje su tehnike koje to mjere:

- ``black_hat``: zatvaranje minus slika; ostaju tamni detalji manji od elementa (grinja ~24 px),
  a velike tamne površine tijela nestaju. ``maska_tamnog`` = black-hat veći od praga.
- ``log_odziv``: Laplasijan Gausijana normalizovan po skali (σ² · ∇²G * I); tamna okrugla mrlja
  poluprečnika ≈ σ·√2 daje jak pozitivan odziv u centru.
- ``u_lab``: CIE Lab (OpenCV, uint8: L 0–255, a* i b* pomjereni za 128); a* = crveno–zeleno.
- ``razdvoji_mrlje``: distance transform + watershed, za mrlje spojene uskim vratom.
- ``maska_odsjaja`` / ``ukloni_odsjaj``: male svijetle i blijede tačke (odsjaj na sjajnoj grinji)
  nađu se white top-hatom na svjetlini i popune bojom okoline (``cv2.inpaint``, Telea), da maska
  boje pokrije cijelu grinju.

Sve radi na normalizovanoj slici (``normalizuj``).
"""

from __future__ import annotations

import cv2
import numpy as np


def svjetlina(slika: np.ndarray) -> np.ndarray:
    """Kanal V (HSV, OpenCV) RGB slike; isti kanal na kojem radi CLAHE u normalizaciji."""
    return cv2.cvtColor(slika, cv2.COLOR_RGB2HSV)[:, :, 2]


def black_hat(kanal: np.ndarray, element: int = 31) -> np.ndarray:
    """Morfološki black-hat: zatvaranje(kanal) − kanal, eliptični element.

    Ulaz:
        kanal: siva slika uint8 (npr. ``svjetlina``).
        element: veličina elementa u px; ostaju tamni detalji uži od elementa.
    Izlaz:
        uint8 iste veličine; vrijednost = koliko je piksel tamniji od svoje okoline.
    """
    if element < 3:
        raise ValueError("Element mora biti bar 3 px.")
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (element, element))
    return cv2.morphologyEx(kanal, cv2.MORPH_BLACKHAT, el)


def maska_tamnog(slika: np.ndarray, element: int = 31, prag: int = 20) -> np.ndarray:
    """Pikseli bar ``prag`` nivoa tamniji od okoline (black-hat na svjetlini > prag).

    Ulaz:
        slika: RGB, uint8, normalizovana.
        element: veličina elementa u px.
        prag: koliko nivoa svjetline (0–255) piksel mora biti tamniji od okoline.
    Izlaz:
        maska uint8: 255 = lokalno tamno, 0 = ostalo. Koristi se kao ``uslov`` u ``maska_kandidata``.
    """
    return np.where(black_hat(svjetlina(slika), element) > prag, 255, 0).astype(np.uint8)


def log_odziv(kanal: np.ndarray, sigma: float = 8.0) -> np.ndarray:
    """Laplasijan Gausijana normalizovan po skali: σ² · ∇²(G_σ * kanal).

    Tamna mrlja na svjetlijoj okolini daje pozitivan odziv, najjači kad je poluprečnik mrlje
    oko σ·√2 (za grinju ~12 px → σ ≈ 8).

    Ulaz:
        kanal: siva slika (uint8 ili float).
        sigma: skala u px.
    Izlaz:
        float32 iste veličine.
    """
    if sigma <= 0:
        raise ValueError("sigma mora biti > 0.")
    zamucena = cv2.GaussianBlur(kanal.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    return (sigma ** 2) * cv2.Laplacian(zamucena, cv2.CV_32F, ksize=3)


def u_lab(slika: np.ndarray) -> np.ndarray:
    """RGB uint8 → Lab uint8 (OpenCV: L 0–255, a* i b* = vrijednost + 128)."""
    return cv2.cvtColor(slika, cv2.COLOR_RGB2LAB)


def razdvoji_mrlje(maska: np.ndarray, udio_vrha: float = 0.5) -> np.ndarray:
    """Razdvoji mrlje spojene uskim vratom: distance transform → vrhovi → watershed.

    Ulaz:
        maska: > 0 = kandidat.
        udio_vrha: vrh (sjeme) je dio mrlje udaljen od ruba bar ``udio_vrha`` × najveća udaljenost
            u toj mrlji; manje = više dijelova.
    Izlaz:
        maska uint8 (255 / 0) iste veličine, sa linijama razdvajanja širine 1 px uklonjenim.
    """
    binarna = (maska > 0).astype(np.uint8)
    if not binarna.any():
        return np.zeros_like(binarna)
    udaljenost = cv2.distanceTransform(binarna, cv2.DIST_L2, 5)
    broj, oznake = cv2.connectedComponents(binarna, connectivity=8)
    sjeme = np.zeros_like(binarna)
    for i in range(1, broj):
        dio = oznake == i
        sjeme[dio & (udaljenost >= udio_vrha * udaljenost[dio].max())] = 1
    _, markeri = cv2.connectedComponents(sjeme, connectivity=8)
    markeri = markeri + 1                       # pozadina = 1, sjemena 2, 3, ...
    markeri[(binarna == 1) & (sjeme == 0)] = 0  # nepoznato: dijeli watershed
    slika = cv2.cvtColor(binarna * 255, cv2.COLOR_GRAY2BGR)
    markeri = cv2.watershed(slika, markeri.astype(np.int32))
    return np.where((markeri > 1) & (binarna == 1), 255, 0).astype(np.uint8)


def maska_odsjaja(slika: np.ndarray, element: int = 9, prag: int = 30, max_s: int = 60) -> np.ndarray:
    """Odsjaji: tačke manje od elementa, bar ``prag`` nivoa svjetlije od okoline i blijede.

    White top-hat na svjetlini V (V − otvaranje(V)) > prag, i zasićenost S < ``max_s``.

    Ulaz:
        slika: RGB, uint8, normalizovana.
        element: veličina elementa u px (odsjaji uži od njega).
        prag: koliko nivoa svjetline (0–255) tačka mora biti svjetlija od okoline.
        max_s: najveća zasićenost odsjaja (0–255); odsjaj je skoro bijel.
    Izlaz:
        maska uint8: 255 = odsjaj, 0 = ostalo.
    """
    if element < 3:
        raise ValueError("Element mora biti bar 3 px.")
    hsv = cv2.cvtColor(slika, cv2.COLOR_RGB2HSV)
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (element, element))
    top_hat = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_TOPHAT, el)
    return np.where((top_hat > prag) & (hsv[:, :, 1] < max_s), 255, 0).astype(np.uint8)


def ukloni_odsjaj(slika: np.ndarray, element: int = 9, prag: int = 30, max_s: int = 60,
                  poluprecnik: int = 3) -> np.ndarray:
    """Slika u kojoj su odsjaji (``maska_odsjaja``) popunjeni bojom okoline (inpainting, Telea).

    Ulaz:
        slika: RGB, uint8, normalizovana.
        element, prag, max_s: kao u ``maska_odsjaja``.
        poluprecnik: koliko daleko (px) inpainting gleda okolinu.
    Izlaz:
        RGB uint8 iste veličine; pikseli van odsjaja su nepromijenjeni.
    """
    maska = maska_odsjaja(slika, element, prag, max_s)
    if not maska.any():
        return slika.copy()
    return cv2.inpaint(slika, maska, poluprecnik, cv2.INPAINT_TELEA)

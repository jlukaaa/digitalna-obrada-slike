"""Granice boje iz podataka: omjer histograma boje grinje i tijela (#92, korak 2).

Umjesto pravougaonog opsega po kanalu ("kutija", ``boja.maska_kandidata``), boja svakog piksela se
ocijeni brojem: koliko je puta ta kombinacija boje češća na označenim grinjama nego na tijelu pčele.

- boja se zapiše u HSV (OpenCV, H 0–179) ili Lab (OpenCV, sva tri kanala 0–255);
- svaki kanal se podijeli na ``nivoa`` jednakih dijelova (npr. 16), pa je histogram 3D sa nivoa³ polja;
- omjer = P(boja | grinja) / P(boja | tijelo), sa Laplaceovim izglađivanjem (``alfa`` u svako polje),
  da polja bez ijednog piksela ne daju 0 ili beskonačno; čuva se kao log10 (0 = jednako često,
  1 = 10 puta češće na grinji, −1 = 10 puta češće na tijelu);
- maska: piksel čiji je log10 omjer ≥ ``prag``, pa ista morfologija i presjek sa tijelom kao u boji.

Ovo je histogram backprojection (kao ``cv2.calcBackProject``), sa omjerom dva histograma.
"""

from __future__ import annotations

import cv2
import numpy as np

from varoa.klasicno.boja import popuni_rupe as _popuni_rupe

PROSTORI = ("hsv", "lab")


def u_prostor(slika: np.ndarray, prostor: str) -> np.ndarray:
    """RGB uint8 → HSV ili Lab (OpenCV skale), uint8 istog oblika."""
    if prostor == "hsv":
        return cv2.cvtColor(slika, cv2.COLOR_RGB2HSV)
    if prostor == "lab":
        return cv2.cvtColor(slika, cv2.COLOR_RGB2LAB)
    raise ValueError(f"Nepoznat prostor boje '{prostor}' (dozvoljeno: {', '.join(PROSTORI)}).")


def polja(pikseli: np.ndarray, prostor: str, nivoa: int = 16) -> np.ndarray:
    """Redni broj polja 3D histograma za svaki piksel (0 .. nivoa³ − 1).

    Ulaz:
        pikseli: već u ``prostor`` (iz ``u_prostor``), bilo kojeg oblika (..., 3), uint8.
    Izlaz:
        int niz oblika (...).
    """
    p = np.asarray(pikseli).astype(np.int32)
    prvi = 180 if prostor == "hsv" else 256              # H u OpenCV-u ima 180 vrijednosti
    k0 = np.minimum(p[..., 0] * nivoa // prvi, nivoa - 1)
    k1 = p[..., 1] * nivoa // 256
    k2 = p[..., 2] * nivoa // 256
    return (k0 * nivoa + k1) * nivoa + k2


def napravi_model(pikseli_grinje: np.ndarray, pikseli_tijela: np.ndarray, prostor: str,
                  nivoa: int = 16, alfa: float = 1.0) -> dict:
    """Model boje iz piksela grinje i piksela tijela (oba već u ``prostor``, oblik (n, 3)).

    Izlaz:
        {"prostor", "nivoa", "log_omjer": niz dužine nivoa³, "piksela_grinje", "piksela_tijela"}.
    """
    if len(pikseli_grinje) == 0 or len(pikseli_tijela) == 0:
        raise ValueError("Za model trebaju i pikseli grinje i pikseli tijela.")
    k = nivoa ** 3
    g = np.bincount(polja(pikseli_grinje, prostor, nivoa).ravel(), minlength=k)
    t = np.bincount(polja(pikseli_tijela, prostor, nivoa).ravel(), minlength=k)
    return model_iz_brojeva(g, t, prostor, nivoa, alfa)


def model_iz_brojeva(g: np.ndarray, t: np.ndarray, prostor: str, nivoa: int = 16, alfa: float = 1.0) -> dict:
    """Isto kao ``napravi_model``, ali iz već prebrojanih histograma (dužine nivoa³), npr. zbir po slikama."""
    k = nivoa ** 3
    g, t = np.asarray(g, np.float64), np.asarray(t, np.float64)
    if g.shape != (k,) or t.shape != (k,):
        raise ValueError(f"Histogrami moraju imati {k} polja.")
    if g.sum() == 0 or t.sum() == 0:
        raise ValueError("Za model trebaju i pikseli grinje i pikseli tijela.")
    p_g = (g + alfa) / (g.sum() + alfa * k)
    p_t = (t + alfa) / (t.sum() + alfa * k)
    return {"prostor": prostor, "nivoa": nivoa, "log_omjer": np.log10(p_g / p_t).astype(np.float32),
            "piksela_grinje": int(g.sum()), "piksela_tijela": int(t.sum())}


def omjer_slike(slika: np.ndarray, model: dict) -> np.ndarray:
    """log10 omjer za svaki piksel RGB slike (float32, oblik (visina, širina))."""
    return model["log_omjer"][polja(u_prostor(slika, model["prostor"]), model["prostor"], model["nivoa"])]


def maska_iz_omjera(omjer: np.ndarray, prag: float, tijelo: np.ndarray | None = None, otvaranje: int = 5,
                    zatvaranje: int = 5, popuni_rupe: bool = False) -> np.ndarray:
    """Maska kandidata iz log10 omjera: omjer ≥ prag → otvaranje → zatvaranje → presjek sa tijelom → rupe.

    Morfologija je ista kao u ``boja.maska_kandidata``. Izlaz: uint8, 255 = kandidat.
    """
    maska = np.where(omjer >= prag, 255, 0).astype(np.uint8)

    def element(n):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))

    if otvaranje > 1:
        maska = cv2.morphologyEx(maska, cv2.MORPH_OPEN, element(otvaranje))
    if zatvaranje > 1:
        maska = cv2.morphologyEx(maska, cv2.MORPH_CLOSE, element(zatvaranje))
    if tijelo is not None:
        maska[tijelo == 0] = 0
    if popuni_rupe:  # tek poslije presjeka sa tijelom (vidi boja.maska_kandidata)
        maska = _popuni_rupe(maska)
        if tijelo is not None:
            maska[tijelo == 0] = 0
    return maska

"""Procjena kandidata na slikama ručno označenim u #51 (koristi se u #54 i #90).

Za svaku mrlju maske kandidata određuje se vrsta:

- ``grinja``: mrlja koja najviše prekriva označenu grinju (po jedna za svaku grinju);
- ``polen``: mrlja koja dodiruje označenu grudvicu polena;
- ``tijelo``: sve ostale (lažne mrlje).

Pa se za zadani filter oblika izmjeri: koliko grinja prođe, koliko lažnih kandidata ostane po
slici i koliko često je najbolji kandidat (najveća mrlja) baš grinja.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from varoa.klasicno.boja import maska_elipse, maska_okvira
from varoa.klasicno.oblik import najbolji, prolazi
from varoa.klasicno.oznacavanje import FAJL, FOLDER, OZNACENO, ucitaj_oznake
from varoa.podaci.priprema import FAJL_PODJELE

GRINJA, POLEN, TIJELO = "grinja", "polen", "tijelo"


def ucitaj_oznacene_train(rezultati: Path, dataset: Path) -> tuple[pd.DataFrame, int]:
    """Označeni pravougaonici iz #51 za slike koje su po sadašnjoj podjeli u train dijelu.

    Izlaz:
        (tabela sa kolonama ime, klasa, x, y, sirina, visina; broj preskočenih slika van train dijela).
    """
    oznake = pd.DataFrame(ucitaj_oznake(Path(rezultati) / FOLDER / FAJL))
    if oznake.empty:
        raise FileNotFoundError(f"Nema oznaka u {Path(rezultati) / FOLDER / FAJL}.")
    oznake = oznake[oznake["status"] == OZNACENO].copy()
    for k in ("x", "y", "sirina", "visina"):
        oznake[k] = oznake[k].astype(int)
    with open(Path(dataset) / FAJL_PODJELE, newline="", encoding="utf-8") as f:
        dio = {r["ime"]: r["dio"] for r in csv.DictReader(f)}
    u_train = oznake["ime"].map(dio) == "train"
    van = oznake.loc[~u_train, "ime"].nunique()
    return oznake[u_train].reset_index(drop=True), int(van)


def pripisi_mrlje(lista: list[dict], oblik: tuple[int, int], okviri, vrsta_slike: str) -> tuple[list[str], int]:
    """Vrsta svake mrlje (grinja / polen / tijelo) prema označenim elipsama.

    Ulaz:
        lista: mrlje iz ``oblik.mrlje`` (sa "kontura").
        oblik: (visina, širina) slike.
        okviri: pravougaonici (x, y, sirina, visina) označeni na slici.
        vrsta_slike: "varoa" (okviri su grinje) ili "polen".
    Izlaz:
        (vrsta za svaku mrlju istim redom, broj grinja bez ijedne mrlje).
    """
    oznaka_mrlje = np.zeros(oblik, dtype=np.int32)
    for i, m in enumerate(lista, start=1):
        cv2.drawContours(oznaka_mrlje, [m["kontura"]], -1, i, -1)
    vrste = [TIJELO] * len(lista)
    promasene = 0
    for okvir in okviri:
        pokrivene = oznaka_mrlje[maska_elipse(oblik, okvir)]
        pokrivene = pokrivene[pokrivene > 0]
        if vrsta_slike == "varoa":
            if len(pokrivene) == 0:
                promasene += 1
                continue
            vrste[np.bincount(pokrivene).argmax() - 1] = GRINJA
        else:
            for i in np.unique(pokrivene):
                if vrste[i - 1] == TIJELO:
                    vrste[i - 1] = POLEN
    return vrste, promasene


def pokrivenost(maska: np.ndarray, okviri) -> list[float]:
    """Za svaki označeni pravougaonik: udio piksela upisane elipse koje maska pokrije (0–1)."""
    return [float((maska[maska_elipse(maska.shape, o)] > 0).mean()) for o in okviri]


def kvalitet_grinja(maska: np.ndarray, okviri) -> list[tuple[float, float]]:
    """Za svaku označenu grinju: (pokrivenost, omjer mrlje i elipse) (#92).

    - pokrivenost: udio piksela elipse grinje koje maska pokrije (0–1);
    - omjer: površina svih mrlja maske koje dodiruju elipsu podijeljena sa površinom elipse
      (≈ 1 mrlja je grinja; > 1 oreol ili spojeno sa tijelom; 0 = maska ne dodiruje grinju).
    """
    m = (maska > 0).astype(np.uint8)
    _, oznake, stat, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    rezultat = []
    for o in okviri:
        elipsa = maska_elipse(m.shape, o)
        povrsina = int(elipsa.sum())
        if povrsina == 0:
            rezultat.append((0.0, 0.0))
            continue
        dodiruju = set(np.unique(oznake[elipsa & (m > 0)])) - {0}
        rezultat.append((float(m[elipsa].mean()),
                         float(sum(stat[i, cv2.CC_STAT_AREA] for i in dodiruju) / povrsina)))
    return rezultat


def lazne_mrlje(maska: np.ndarray, min_povrsina: int = 150, iskljuci=None) -> int:
    """Broj mrlja maske velikih bar ``min_povrsina`` px van označenih pravougaonika ``iskljuci`` (#92)."""
    m = maska > 0
    if iskljuci is not None and len(iskljuci):
        m = m & ~maska_okvira(m.shape, iskljuci)
    _, _, stat, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return int((stat[1:, cv2.CC_STAT_AREA] >= min_povrsina).sum())


def rezime(slike: list[tuple[str, list[tuple[dict, str]]]], filter_oblika: dict | None,
           promasene: int = 0, pokrivenosti: list[float] | None = None) -> dict:
    """Mjere za jedan filter oblika na svim označenim slikama.

    Ulaz:
        slike: [(vrsta_slike, [(mrlja, vrsta_mrlje), ...]), ...].
        filter_oblika: argumenti za ``oblik.prolazi`` (min_povrsina, max_povrsina, max_odnos_osa);
            None = bez filtera.
        promasene: grinje bez ijedne mrlje u maski (iz ``pripisi_mrlje``).
        pokrivenosti: pokrivenost svake označene grinje (iz ``pokrivenost``), za medijan.
    Izlaz:
        grinja_u_maski, grinja_prolazi, broj_grinja, najbolji_je_grinja, slika_sa_varoom,
        lazni_po_slici_varoa, lazni_po_slici_polen, lazni_po_slici (sve slike),
        povrsina_grinje_med, okruglost_grinje_med, odnos_osa_grinje_med (mrlje grinja u maski),
        okruglost_laznih_med, odnos_osa_laznih_med (lažne mrlje ≥ ``min_povrsina`` filtera, prije
        filtera oblika), pokrivenost_grinje_med.
    """
    u_maski, prosle, najbolji_grinja, broj_varoa = 0, 0, 0, 0
    lazni_varoa, lazni_polen, povrsine = [], [], []
    oblik_grinja, oblik_laznih = [], []
    min_p = (filter_oblika or {}).get("min_povrsina", 0)
    for vrsta, lista in slike:
        oblik_grinja += [(m["okruglost"], m["odnos_osa"]) for m, v in lista if v == GRINJA]
        oblik_laznih += [(m["okruglost"], m["odnos_osa"]) for m, v in lista if v != GRINJA and m["povrsina"] >= min_p]
        prosli = [(m, v) for m, v in lista if filter_oblika is None or prolazi(m, **filter_oblika)]
        lazni = sum(v != GRINJA for _, v in prosli)
        if vrsta == "varoa":
            broj_varoa += 1
            u_maski += sum(v == GRINJA for _, v in lista)
            povrsine += [m["povrsina"] for m, v in lista if v == GRINJA]
            prosle += sum(v == GRINJA for _, v in prosli)
            naj = najbolji([m for m, _ in prosli])
            najbolji_grinja += any(m is naj and v == GRINJA for m, v in prosli)
            lazni_varoa.append(lazni)
        else:
            lazni_polen.append(lazni)
    return {
        "grinja_u_maski": u_maski,
        "grinja_prolazi": prosle,
        "broj_grinja": u_maski + promasene,
        "najbolji_je_grinja": najbolji_grinja,
        "slika_sa_varoom": broj_varoa,
        "lazni_po_slici_varoa": round(float(np.mean(lazni_varoa)), 3) if lazni_varoa else 0.0,
        "lazni_po_slici_polen": round(float(np.mean(lazni_polen)), 3) if lazni_polen else 0.0,
        "lazni_po_slici": round(float(np.mean(lazni_varoa + lazni_polen)), 3) if slike else 0.0,
        "povrsina_grinje_med": float(np.median(povrsine)) if povrsine else 0.0,
        "okruglost_grinje_med": _medijan(oblik_grinja, 0),
        "odnos_osa_grinje_med": _medijan(oblik_grinja, 1),
        "okruglost_laznih_med": _medijan(oblik_laznih, 0),
        "odnos_osa_laznih_med": _medijan(oblik_laznih, 1),
        "pokrivenost_grinje_med": round(float(np.median(pokrivenosti)), 3) if pokrivenosti else float("nan"),
    }


def _medijan(parovi: list[tuple[float, float]], i: int) -> float:
    """Medijan i-te vrijednosti iz parova (zaokružen); NaN ako nema parova."""
    return round(float(np.median([p[i] for p in parovi])), 3) if parovi else float("nan")


def auc(pozitivni, negativni) -> float:
    """Površina ispod ROC krive: vjerovatnoća da je slučajan pozitivan veći od slučajnog negativnog.

    0,5 = ne razdvaja, 1 = savršeno (pozitivni veći), 0 = savršeno obrnuto. Jednaki se broje pola.
    """
    p = np.asarray(pozitivni, dtype=np.float64).ravel()
    n = np.asarray(negativni, dtype=np.float64).ravel()
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    rangovi = pd.Series(np.concatenate([p, n])).rank().to_numpy()   # prosječni rang za jednake
    return float((rangovi[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))

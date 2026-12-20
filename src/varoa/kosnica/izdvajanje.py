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

from dataclasses import dataclass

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


def maske(slika: np.ndarray, postavke: dict) -> tuple[np.ndarray, np.ndarray]:
    """Maska pčela i maska uklonjenih ravnih struktura (obje na RADNOJ slici)."""
    _, tamnjenje = mapa_tamnjenja(slika, postavke)
    duzina = postavke["duzina_pcele"] * postavke["radna_skala"]          # dužina pčele u px radne slike
    tamnjenje = cv2.GaussianBlur(tamnjenje, (0, 0), sigmaX=postavke["udio_sigme"] * duzina)
    maska = histereza(tamnjenje, postavke["prag_nizak"], postavke["prag_visok"])
    strukture = ravne_strukture(maska, round(postavke["udio_linije"] * duzina))
    maska = maska & ~strukture

    rz = max(1, round(postavke["udio_zatvaranja"] * duzina))
    ro = max(1, round(postavke["udio_otvaranja"] * duzina))
    m8 = maska.astype(np.uint8)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, disk(rz))         # 1) spoji pruge iste pčele
    m8 = popuni_rupe(m8).astype(np.uint8)                        # 2) puna silueta (pruge, krila)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, disk(ro))          # 3) noge i tanki vratovi do letvica
    return m8 > 0, strukture


def maska_pcela(slika: np.ndarray, postavke: dict) -> np.ndarray:
    """Samo maska pčela (RADNA slika)."""
    return maske(slika, postavke)[0]

def histereza(tamnjenje: np.ndarray, nizak: float, visok: float) -> np.ndarray:
    """Maska iznad niskog praga, ali samo povezane mrlje koje negdje prelaze visok prag."""
    _, oznake = cv2.connectedComponents((tamnjenje > nizak).astype(np.uint8), connectivity=8)
    jake = np.unique(oznake[tamnjenje > visok])
    jake = jake[jake > 0]                          # 0 je pozadina
    return np.isin(oznake, jake)

def osobine_mrlje(maska: np.ndarray) -> dict:
    """Oblik jedne mrlje: dužina i širina (ose elipse istih momenata), ugao velike ose, površina, solidnost."""
    m = maska.astype(np.uint8)
    mom = cv2.moments(m, binaryImage=True)
    povrsina = mom["m00"]
    a, b, c = mom["mu20"] / povrsina, mom["mu11"] / povrsina, mom["mu02"] / povrsina   # kovarijansa piksela
    d = np.sqrt(((a - c) / 2) ** 2 + b ** 2)
    l1, l2 = (a + c) / 2 + d, (a + c) / 2 - d          # varijansa duž velike i male ose
    ugao = 0.5 * np.degrees(np.arctan2(2 * b, a - c))  # ugao velike ose od x-ose (y ide prema dolje)

    konture, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    omotac = cv2.contourArea(cv2.convexHull(np.vstack(konture)))
    return {
        "povrsina": float(povrsina),
        "duzina": float(4 * np.sqrt(l1)),
        "sirina": float(4 * np.sqrt(max(l2, 0))),
        "ugao": float(ugao),
        "solidnost": float(povrsina / max(omotac, 1)),
    }

@dataclass
class Izrez:
    """Jedna mrlja sa slike košnice; razlog=None znači dobra pčela."""
    slika: np.ndarray                    # RGB isječak iz ORIGINALNE slike (okvir + 10 % margine)
    maska: np.ndarray                    # maska mrlje na isječku (bool)
    okvir: tuple[int, int, int, int]     # x, y, širina, visina isječka u originalnoj slici
    ugao: float                          # osa tijela prema vertikali, 0–180° (0 = uspravno), kao u #99 i cv2.ellipse
    duzina: float                        # px originalne slike
    sirina: float
    solidnost: float
    pov_rel: float                       # površina / očekivana površina pčele
    ostrina: float                       # varijansa Laplasijana unutar tijela (pčela skalirana na 200 px)
    uz_strukturu: float                  # udio prstena oko mrlje na uklonjenoj strukturi (odsječena pčela)
    razlog: str | None = None            # None = dobra; inače "rub", "premala", "izduzena", "spojene"


def razlog_odbacivanja(o: dict, na_rubu: bool, p: dict) -> str | None:
    """o: osobine u px ORIGINALNE slike (duzina, sirina, solidnost, pov_rel, ostrina, uz_strukturu).

    Redoslijed je bitan: prvi razlog koji se poklopi se zapiše.
    """
    D = p["duzina_pcele"]
    if na_rubu or o["uz_strukturu"] > p["max_uz_strukturu"]:
        return "rub"
    if o["pov_rel"] < p["min_povrsina"]:
        return "premala"
    if o["sirina"] / o["duzina"] < p["min_odnos"]:
        return "izduzena"
    if (o["pov_rel"] > p["max_povrsina"] or o["duzina"] > p["max_duzina"] * D
            or o["sirina"] > p["max_sirina"] * D or o["solidnost"] < p["min_solidnost"]
            or o["sirina"] / o["duzina"] > p["max_odnos"]):
        return "spojene"
    if o["ostrina"] < p["min_ostrina"]:
        return "mutna"
    return None


def izdvoji_pcele(slika: np.ndarray, postavke: dict | None = None) -> list[Izrez]:
    """Sve mrlje sa slike košnice, svaka sa razlogom (None = dobra pčela)."""
    p = postavke or ucitaj_postavke()
    s, D = p["radna_skala"], p["duzina_pcele"]
    pov_pcele = np.pi / 4 * D * p["udio_sirine"] * D
    m, strukture = maske(slika, p)
    r_prsten = round(p["udio_zatvaranja"] * D * s) + 2               # malo šire od zatvaranja
    n, oznake, stat, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    H, W = slika.shape[:2]

    izrezi = []
    for k in range(1, n):
        x, y, w, h, pov = stat[k]
        if pov < p["min_px_radna"]:
            continue
        o = osobine_mrlje(oznake[y:y + h, x:x + w] == k)
        o = {"duzina": o["duzina"] / s, "sirina": o["sirina"] / s, "ugao": o["ugao"],
             "solidnost": o["solidnost"], "pov_rel": o["povrsina"] / s**2 / pov_pcele}
        na_rubu = x == 0 or y == 0 or x + w == m.shape[1] or y + h == m.shape[0]

        mx, my = round(0.1 * w), round(0.1 * h)                     # margina 10 % (radna slika)
        x0, y0 = max(0, round((x - mx) / s)), max(0, round((y - my) / s))
        x1, y1 = min(W, round((x + w + mx) / s)), min(H, round((y + h + my) / s))
        prozor = (slice(max(0, y - my), y + h + my), slice(max(0, x - mx), x + w + mx))
        maska_rad = (oznake[prozor] == k).astype(np.uint8)
        o["uz_strukturu"] = udio_uz_strukturu(maska_rad > 0, strukture[prozor], r_prsten)
        maska = cv2.resize(maska_rad, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
        o["ostrina"] = ostrina_tijela(slika[y0:y1, x0:x1], maska, o["duzina"])

        izrezi.append(Izrez(
            slika=slika[y0:y1, x0:x1].copy(), maska=maska, okvir=(x0, y0, x1 - x0, y1 - y0),
            ugao=(o["ugao"] - 90) % 180, duzina=o["duzina"], sirina=o["sirina"], solidnost=o["solidnost"],
            pov_rel=o["pov_rel"], ostrina=o["ostrina"], uz_strukturu=o["uz_strukturu"],
            razlog=razlog_odbacivanja(o, na_rubu, p),
        ))
    return izrezi

def ravne_strukture(maska: np.ndarray, duzina_linije: int) -> np.ndarray:
    """Dugačke vertikalne i horizontalne strukture: prorezi uz letvice, rubovi poda, ivice kadra."""
    m8 = maska.astype(np.uint8)
    vertikalna = cv2.getStructuringElement(cv2.MORPH_RECT, (1, duzina_linije))
    horizontalna = cv2.getStructuringElement(cv2.MORPH_RECT, (duzina_linije, 1))
    v = cv2.morphologyEx(m8, cv2.MORPH_OPEN, vertikalna)
    h = cv2.morphologyEx(m8, cv2.MORPH_OPEN, horizontalna)
    return (v | h) > 0

def ostrina_tijela(slika: np.ndarray, maska: np.ndarray, duzina_px: float, ciljna_duzina: int = 200) -> float:
    """Varijansa Laplasijana unutar tijela, na izrezu skaliranom tako da je pčela duga ciljna_duzina px."""
    k = ciljna_duzina / max(duzina_px, 1)
    siva = cv2.cvtColor(slika, cv2.COLOR_RGB2GRAY)
    siva = cv2.resize(siva, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
    m = cv2.resize(maska.astype(np.uint8), (siva.shape[1], siva.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = cv2.erode(m, disk(3)) > 0                     # bez ivice tijela
    lap = cv2.Laplacian(siva, cv2.CV_32F)
    return float(lap[m].var()) if m.any() else 0.0

def udio_uz_strukturu(mrlja: np.ndarray, strukture: np.ndarray, r: int) -> float:
    """Koliki dio prstena širine r oko mrlje leži na uklonjenoj ravnoj strukturi (0–1)."""
    prsten = (cv2.dilate(mrlja.astype(np.uint8), disk(r)) > 0) & ~mrlja
    return float((prsten & strukture).sum() / max(prsten.sum(), 1))

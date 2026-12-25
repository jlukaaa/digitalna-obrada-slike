"""Prevođenje izreza pčele iz slike košnice u BeeAlarmed format (#101).

Ulaz je ``Izrez`` iz #100 (isječak, maska tijela, ugao ose prema vertikali, dužina), a izlaz slika
150 × 300 kakvu CNN i klasična grana očekuju (ulaz za ``analiziraj_pcelu``, #102). Ciljni format je
izmjeren u #99 (``results/kosnica_ciljni_format.csv``):

1. **boja:** bijela tačka, računata na cijeloj slici iz košnice (``balans_slike``) – na samom izrezu je
   pogrešna, jer ga uglavnom pokriva tamna pčela;
2. **rotacija i skala:** osa tijela uspravno, dužina tijela 210 px, centar tijela u centru slike – jedna
   afina transformacija (``matrica_prevoda``);
3. **smjer glave:** glava gore; zadak je polovina tijela sa jačim prugama (``smjer_po_prugama``, arhiva
   v0.2) – ugao iz #100 je 0–180°, pa pčela može biti naopako;
4. **pozadina:** maska tijela (iz #100 ili stroža, ``stroga_maska``) se omekša, a sve van nje postaje
   BeeAlarmed zelena;
5. **drugi krug:** na prevedenoj slici (sada sa zelenom pozadinom) maska tijela klasične grane – ista mjera
   kao za BeeAlarmed u #99 – daje osu i dužinu tijela; ugao i skala se po njoj isprave i slika se prevede
   još jednom iz originala (``drugi_krug``);
6. **boja tijela (opcija, isključena):** srednja vrijednost i rasipanje boje tijela u LAB prostoru se
   prenesu na vrijednosti tipičnog BeeAlarmed tijela (Reinhardov prenos boje, ``prilagodi_boju``).

Balans boje (bijela tačka, ``balans_slike``) i ispravka boje tijela su opcije, ali po zadanim postavkama
isključeni: balans na našim pčelama ne mijenja nijednu odluku, a u povratnom testu jako kvari klasičnu
granu; ispravka boje koja smanji lažne uzbune na našim pčelama sakrije i pravu varou na BeeAlarmed
pčelama (notebook 101, dijelovi 7–10; ``docs/metoda.md``, sekcija 15).

Smjer glave se po zadanim postavkama NE određuje (``smjer: bez``): na BeeAlarmed slikama pruge pogode 57 %,
a oblik 46 % (notebook 101), a CNN je učen i sa slikama okrenutim naopako (``za_trening``).

Uz sliku se vraća i matrica (originalna slika košnice → izlaz), da se kandidati sa prevedene slike
mogu ucrtati na originalnu (``u_original``, ``okvir_u_original``).

Slike su numpy nizovi RGB, uint8.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

from varoa.konfiguracija import KORIJEN_REPOA

FAJL_POSTAVKI = KORIJEN_REPOA / "configs" / "prevodjenje.yaml"
SMJEROVI = ("pruge", "oblik", "bez")
MASKE = ("100", "stroga")


def ucitaj_postavke(fajl: Path | None = None) -> dict:
    with open(fajl or FAJL_POSTAVKI, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class Prevod:
    """Izrez u BeeAlarmed formatu i veza sa originalnom slikom košnice."""
    slika: np.ndarray            # RGB uint8, visina × širina (300 × 150)
    maska: np.ndarray            # maska tijela iz #100 prevedena na izlaz (bool), bez proširenja
    matrica: np.ndarray          # 2 × 3 afina: tačka (x, y) ORIGINALNE slike košnice → tačka izlaza
    okrenuta: bool               # True = poslije rotacije ose pčela je okrenuta za 180° (glava je bila dolje)
    pouzdanost_smjera: float     # 0–1: koliko se dvije polovine tijela razlikuju (0 = nagađanje)
    skala: float                 # umanjenje (izlaz px / original px), konačno
    ispravka_ugla: float = 0.0   # stepeni, drugi krug (0 = nije ispravljano)
    ispravka_duzine: float = 1.0 # faktor skale iz drugog kruga (1 = nije ispravljano)


# ---------- balans boje ----------

def balans_slike(slika: np.ndarray, procenat: float = 1.0) -> np.ndarray:
    """Faktori bijele tačke (R, G, B) za cijelu sliku: najsvjetlijih ``procenat`` % po kanalu → 255.

    Isto kao ``razlike.bijela_tacka`` (#99), ali vraća faktore, da se izračunaju jednom po slici
    košnice i primijene na svaki izrez.
    """
    vrh = np.percentile(np.asarray(slika).reshape(-1, 3), 100 - procenat, axis=0)
    return 255.0 / np.maximum(vrh, 1e-6)


def balans_za(slika: np.ndarray, postavke: dict) -> np.ndarray | None:
    """Faktori balansa za cijelu sliku košnice po postavkama (``balans: bez`` → None)."""
    if postavke.get("balans", "bez") == "bez":
        return None
    return balans_slike(slika, postavke["balans_procenat"])


def primijeni_balans(slika: np.ndarray, faktori: np.ndarray) -> np.ndarray:
    return np.clip(slika.astype(np.float32) * np.asarray(faktori, np.float32), 0, 255).astype(np.uint8)


# ---------- smjer glave ----------

def smjer_po_prugama(siva: np.ndarray, maska: np.ndarray) -> tuple[bool, float]:
    """Da li je glava gore na USPRAVNOJ pčeli (arhiva v0.2, ``_smjer_po_prugama``).

    Zadak ima pruge, pa profil svjetline duž tijela tamo jako oscilira. Profil se uzima iz srednje
    trećine širine maske (bez krila i ruba), iz njega se oduzme spori trend (pomični prosjek 1/6
    dužine) i uporedi "prugasta energija" gornje i donje polovine (bez 5 % na krajevima).

    Izlaz: (glava_gore, pouzdanost 0–1). Bez maske: (True, 0.0).
    """
    redovi = np.nonzero(maska.any(axis=1))[0]
    if redovi.size < 4:
        return True, 0.0
    r1, r2 = redovi[0], redovi[-1]
    h = r2 - r1 + 1
    profil = np.full(h, np.nan)
    for j in range(h):
        kol = np.nonzero(maska[r1 + j])[0]
        if kol.size == 0:
            continue
        w = kol.size
        sredina = kol[max(0, round(w / 3) - 1):max(1, round(2 * w / 3))]
        profil[j] = siva[r1 + j, sredina].mean()
    ok = ~np.isnan(profil)
    profil = np.interp(np.arange(h), np.nonzero(ok)[0], profil[ok])

    prozor = max(3, round(h / 6))
    detalj = profil - np.convolve(profil, np.ones(prozor) / prozor, mode="same")
    rub, pola = round(0.05 * h), round(h / 2)
    e_gore = float(np.sum(detalj[rub:pola] ** 2))
    e_dolje = float(np.sum(detalj[pola:h - rub] ** 2))
    return e_dolje >= e_gore, abs(e_dolje - e_gore) / max(e_dolje + e_gore, 1e-12)


def smjer_po_obliku(maska: np.ndarray) -> tuple[bool, float]:
    """Da li je glava gore na USPRAVNOJ pčeli po obliku: zadak je veći od glave, pa polovina maske sa
    više piksela je zadak. Samo za poređenje sa prugama (notebook 101); (glava_gore, pouzdanost)."""
    redovi = np.nonzero(maska.any(axis=1))[0]
    if redovi.size < 4:
        return True, 0.0
    pola = (redovi[0] + redovi[-1] + 1) // 2
    gore, dolje = float(maska[:pola].sum()), float(maska[pola:].sum())
    return dolje >= gore, abs(dolje - gore) / max(dolje + gore, 1)


def smjer_glave(siva: np.ndarray, maska: np.ndarray, metoda: str = "pruge") -> tuple[bool, float]:
    if metoda == "pruge":
        return smjer_po_prugama(siva, maska)
    if metoda == "oblik":
        return smjer_po_obliku(maska)
    if metoda == "bez":
        return True, 0.0
    raise ValueError(f"Nepoznata metoda smjera '{metoda}'; moguće: {', '.join(SMJEROVI)}.")


# ---------- maska ----------

def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def stroga_maska(izrez, prag: float = 0.25, zatvaranje: float = 0.03, zamucenje: float = 0.005) -> np.ndarray:
    """Stroža maska pčele na punoj rezoluciji isječka: samo pikseli tamniji od drveta.

    Maska iz #100 je pravljena na 4× manjoj slici i ima popunjene rupe, pa obuhvata i drvo između nogu i
    ispod krila. Ovdje se svjetlina drveta procijeni iz isječka VAN (proširene) maske #100 (medijan), a
    pčela su pikseli relativno tamniji od drveta za više od ``prag`` (isto kao ``prag_nizak`` u #100),
    unutar malo proširene maske #100. Zatvaranje spaja svijetle pruge zatka (uže od 2 × ``zatvaranje``) sa
    tijelom, a šire praznine (drvo između nogu) ostaju; zatim popunjavanje rupa i najveća mrlja.
    Dužine (``zatvaranje``, ``zamucenje``) su udio dužine pčele. Kad drveta u isječku nema dovoljno,
    vraća masku iz #100.
    """
    D = izrez.duzina
    m100 = izrez.maska.astype(np.uint8)
    siva = cv2.cvtColor(izrez.slika, cv2.COLOR_RGB2GRAY).astype(np.float32)
    drvo = cv2.dilate(m100, _disk(max(1, round(0.03 * D)))) == 0
    if drvo.sum() < 200:
        return izrez.maska.copy()
    poz = float(np.median(siva[drvo]))
    if zamucenje > 0:
        siva = cv2.GaussianBlur(siva, (0, 0), zamucenje * D)
    tamnjenje = (poz - siva) / max(poz, 1.0)
    m = ((tamnjenje > prag) & (cv2.dilate(m100, _disk(max(1, round(0.01 * D)))) > 0)).astype(np.uint8)
    r = round(zatvaranje * D)
    if r > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disk(r))
    n, oznake, stat, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return izrez.maska.copy()
    najveca = (oznake == 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    konture, _ = cv2.findContours(najveca, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    puna = np.zeros_like(najveca)
    cv2.drawContours(puna, konture, -1, 1, thickness=cv2.FILLED)       # rupe unutar pčele
    return puna > 0


@lru_cache(maxsize=1)
def _postavke_klasicno() -> dict:
    from varoa.klasicno.predobrada import ucitaj_postavke as ucitaj_klasicno
    return ucitaj_klasicno()


def maska_klasicno(slika: np.ndarray) -> np.ndarray:
    """Maska tijela klasične grane (bool) – ista kao kod BeeAlarmed slika."""
    from varoa.klasicno.predobrada import normalizuj
    from varoa.klasicno.tijelo import maska_tijela

    pk = _postavke_klasicno()
    norm = pk["normalizacija"]
    return maska_tijela(normalizuj(slika, norm), norm["referenca_pozadine"], **pk["maska_tijela"]) > 0


def elipsa_klasicno(slika: np.ndarray) -> dict | None:
    """Elipsa tijela iz maske klasične grane – ista mjera kao za BeeAlarmed u #99 (dužina = klikovi, ugao ±2°)."""
    from varoa.kosnica.razlike import elipsa_iz_maske

    return elipsa_iz_maske(maska_klasicno(slika))


# ---------- boja tijela ----------

KANALI = {"lab": [0, 1, 2], "ab": [1, 2]}


def statistika_boje(slika: np.ndarray, maska: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Srednja vrijednost i std piksela pod maskom u LAB prostoru (OpenCV, 0–255 po kanalu)."""
    lab = cv2.cvtColor(slika, cv2.COLOR_RGB2LAB)[maska].astype(np.float64)
    if len(lab) == 0:
        raise ValueError("Maska tijela je prazna.")
    return lab.mean(axis=0), lab.std(axis=0)


def prilagodi_boju(slika: np.ndarray, maska: np.ndarray, cilj_srednja, cilj_std, kanali: str = "lab",
                   tijelo: np.ndarray | None = None) -> np.ndarray:
    """Reinhardov prenos boje: (x − m) / s · s_cilj + m_cilj za izabrane LAB kanale.

    Ulaz:
        slika: RGB uint8.
        maska: pikseli na koje se ispravka PRIMJENJUJE (npr. cijela pčela, bez pozadine).
        cilj_srednja, cilj_std: tipično BeeAlarmed tijelo (LAB, po kanalu).
        kanali: "lab" (boja i svjetlina) ili "ab" (samo boja).
        tijelo: pikseli iz kojih se RAČUNA statistika; None = ``maska``.
    """
    if kanali not in KANALI:
        raise ValueError(f"Nepoznati kanali '{kanali}'; moguće: {', '.join(KANALI)}.")
    m, s = statistika_boje(slika, maska if tijelo is None else tijelo)
    lab = cv2.cvtColor(slika, cv2.COLOR_RGB2LAB).astype(np.float32)
    for k in KANALI[kanali]:
        faktor = float(cilj_std[k]) / max(float(s[k]), 1.0)
        lab[..., k][maska] = (lab[..., k][maska] - m[k]) * faktor + float(cilj_srednja[k])
    izlaz = cv2.cvtColor(np.clip(lab, 0, 255).round().astype(np.uint8), cv2.COLOR_LAB2RGB)
    rez = slika.copy()
    rez[maska] = izlaz[maska]
    return rez


# ---------- geometrija ----------

def centar_maske(maska: np.ndarray) -> tuple[float, float]:
    m = cv2.moments(np.asarray(maska, np.uint8), binaryImage=True)
    if m["m00"] == 0:
        raise ValueError("Maska izreza je prazna.")
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def matrica_prevoda(izrez, postavke: dict) -> tuple[np.ndarray, float]:
    """Afina matrica 2 × 3 (koordinate ISJEČKA → izlaz) i skala: rotacija za ``izrez.ugao`` (osa
    uspravno), umanjenje na ``duzina_tijela`` i centar maske u centar izlaza. Smjer glave nije uključen."""
    p = postavke
    skala = p["duzina_tijela"] / (izrez.duzina * p["korekcija_duzine"])
    cx, cy = centar_maske(izrez.maska)
    # cv2: rotacija za +ugao vraća osu (-sin a, cos a) na vertikalu (0, 1) – vidi test_osa_uspravna
    M = cv2.getRotationMatrix2D((cx, cy), float(izrez.ugao), skala)
    M[0, 2] += (p["sirina"] - 1) / 2 - cx
    M[1, 2] += (p["visina"] - 1) / 2 - cy
    return M, skala


def _okreni_180(M: np.ndarray, sirina: int, visina: int) -> np.ndarray:
    """Matrica poslije okretanja izlaza za 180° oko centra (isto kao np.rot90(slika, 2))."""
    F = np.array([[-1.0, 0.0, sirina - 1.0], [0.0, -1.0, visina - 1.0], [0.0, 0.0, 1.0]])
    return (F @ np.vstack([M, [0.0, 0.0, 1.0]]))[:2]


# ---------- prevođenje ----------

def _sastavi(rgb: np.ndarray, maska_src: np.ndarray, M: np.ndarray, p: dict):
    """Prevedi isječak i masku matricom M i postavi pozadinu (meka ivica, van maske BeeAlarmed boja).
    Vraća (slika, maska, pcela, alfa): pcela je prevedeni isječak bez pozadine, alfa udio pčele po pikselu."""
    W, H, D = p["sirina"], p["visina"], p["duzina_tijela"]
    skala = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    pcela = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_AREA if skala < 1 else cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    maska = cv2.warpAffine(maska_src.astype(np.uint8) * 255, M, (W, H), flags=cv2.INTER_LINEAR,
                           borderValue=0) > 127
    alfa = maska.astype(np.uint8)
    r = round(p["prosirenje_maske"] * D)
    if r > 0:
        alfa = cv2.dilate(alfa, _disk(r))
    alfa = alfa.astype(np.float32)
    sigma = p["meki_rub"] * D
    if sigma > 0:
        alfa = cv2.GaussianBlur(alfa, (0, 0), sigma)
    alfa = alfa[..., None]
    return _spoji_pozadinu(pcela, alfa, p), maska, pcela, alfa


def _spoji_pozadinu(pcela: np.ndarray, alfa: np.ndarray, p: dict) -> np.ndarray:
    pozadina = np.asarray(p["boja_pozadine"], np.float32)
    return np.clip(alfa * pcela.astype(np.float32) + (1 - alfa) * pozadina, 0, 255).round().astype(np.uint8)


def ispravka_drugog_kruga(slika: np.ndarray, p: dict) -> np.ndarray | None:
    """Afina ispravka 2 × 3 (izlaz → izlaz) iz elipse klasične grane: osa uspravno, dužina ``duzina_tijela``,
    centar elipse u centar slike. None ako maske nema ili je ispravka van granica iz postavki."""
    e = elipsa_klasicno(slika)
    if e is None or e["duzina"] <= 0:
        return None
    ugao = e["ugao"] if e["ugao"] <= 90 else e["ugao"] - 180           # -90..90
    faktor = p["duzina_tijela"] / e["duzina"]
    od, do = p["granice_ispravke_duzine"]
    if abs(ugao) > p["max_ispravka_ugla"] or not od <= faktor <= do:
        return None
    C = cv2.getRotationMatrix2D((e["cx"], e["cy"]), ugao, faktor)
    C[0, 2] += (p["sirina"] - 1) / 2 - e["cx"]
    C[1, 2] += (p["visina"] - 1) / 2 - e["cy"]
    return C


def _spoji(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrica koja radi prvo B, pa A (obje 2 × 3)."""
    return (np.vstack([A, [0, 0, 1]]) @ np.vstack([B, [0, 0, 1]]))[:2]


def u_beealarmed(izrez, postavke: dict | None = None, balans: np.ndarray | None = None) -> Prevod:
    """Izrez iz #100 → slika 150 × 300 kao BeeAlarmed (vidi opis modula).

    Ulaz:
        izrez: ``varoa.kosnica.izdvajanje.Izrez`` (koriste se slika, maska, okvir, ugao, duzina).
        postavke: ``configs/prevodjenje.yaml``; None = učitaj.
        balans: faktori iz ``balans_slike`` za CIJELU sliku košnice; None = bez balansa boje.
    """
    p = postavke or ucitaj_postavke()
    W, H = p["sirina"], p["visina"]
    if p["maska"] not in MASKE:
        raise ValueError(f"Nepoznata maska '{p['maska']}'; moguće: {', '.join(MASKE)}.")
    rgb = izrez.slika if balans is None else primijeni_balans(izrez.slika, balans)
    if p["maska"] == "stroga":
        s = p["stroga_maska"]
        maska_src = stroga_maska(izrez, s["prag"], s["zatvaranje"], s["zamucenje"])
    else:
        maska_src = izrez.maska

    M, skala = matrica_prevoda(izrez, p)
    if p["smjer"] != "bez":
        pcela = cv2.warpAffine(rgb, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
        maska = cv2.warpAffine(izrez.maska.astype(np.uint8) * 255, M, (W, H), borderValue=0) > 127
        glava_gore, pouzdanost = smjer_glave(cv2.cvtColor(pcela, cv2.COLOR_RGB2GRAY), maska, p["smjer"])
        if not glava_gore:
            M = _okreni_180(M, W, H)
    else:
        glava_gore, pouzdanost = True, 0.0
    slika, maska, pcela, alfa = _sastavi(rgb, maska_src, M, p)

    ispravka_ugla, ispravka_duzine = 0.0, 1.0
    if p["drugi_krug"]:
        C = ispravka_drugog_kruga(slika, p)
        if C is not None:
            ispravka_duzine = float(np.sqrt(abs(np.linalg.det(C[:, :2]))))
            ispravka_ugla = float(np.degrees(np.arctan2(C[0, 1], C[0, 0])))
            M = _spoji(C, M)
            skala *= ispravka_duzine
            slika, maska, pcela, alfa = _sastavi(rgb, maska_src, M, p)

    b = p.get("boja", {"metoda": "bez"})
    if b["metoda"] == "lab":
        tijelo = maska_klasicno(slika)
        if tijelo.sum() > 0:
            pcela = prilagodi_boju(pcela, np.ones(pcela.shape[:2], bool), b["cilj_srednja"], b["cilj_std"],
                                   b["kanali"], tijelo=tijelo)
            slika = _spoji_pozadinu(pcela, alfa, p)
    elif b["metoda"] != "bez":
        raise ValueError(f"Nepoznata metoda boje '{b['metoda']}'; moguće: bez, lab.")

    # isječak → originalna slika: tačka P originala je P − (x0, y0) u isječku
    x0, y0 = izrez.okvir[:2]
    M_orig = M.copy()
    M_orig[:, 2] -= M[:, :2] @ np.array([x0, y0], float)
    return Prevod(slika, maska, M_orig, not glava_gore, float(pouzdanost), float(skala),
                  ispravka_ugla, ispravka_duzine)


def u_original(tacke, matrica: np.ndarray) -> np.ndarray:
    """Tačke (n, 2) sa prevedene slike → koordinate originalne slike košnice."""
    t = np.asarray(tacke, float).reshape(-1, 2)
    inv = cv2.invertAffineTransform(np.asarray(matrica, float))
    return t @ inv[:, :2].T + inv[:, 2]


def okvir_u_original(okvir, matrica: np.ndarray) -> np.ndarray:
    """Okvir (x, y, w, h) sa prevedene slike → 4 ugla (4, 2) na originalnoj slici (zarotiran četvorougao)."""
    x, y, w, h = okvir
    return u_original([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], matrica)

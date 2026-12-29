"""Šta razlikuje grinju od lažnih mrlja na pčelama iz košnice (#114, korak 2 – analiza, bez nove obrade).

Za svaku **train** pčelu iz podjele (#117, provjera #114):

1. izdvajanje (#100) na originalnoj slici i izrez sa istim okvirom kao u podjeli;
2. prevođenje u BeeAlarmed format (#101) – tijelo je uvijek ~210 px, pa su veličine uporedive;
3. regije:
   - **grinja**: krug nacrtan oko grinje (``oznacavanje grinje``), preveden na izlaz;
   - **kandidat**: mrlja postojeće klasične grane (``koraci_skora``); na pčeli sa grinjom se kandidat
     koji dodiruje krug broji kao "kandidat_na_grinji" (klasična grana je našla grinju), ostali kao
     "kandidat_pored_grinje";
4. osobine regije **u odnosu na tijelo iste pčele** (medijan LAB stroge maske tijela bez regija):
   ``dL``, ``da``, ``db``, ``dE`` (razlika medijana regije i tijela, CIELAB jedinice), ``kontrast_L``
   (medijan L prstena oko regije na tijelu minus medijan L regije; > 0 = regija tamnija od okoline),
   ``precnik`` (px izlaza; krug: 2 r, mrlja: prečnik kruga iste površine), ``polozaj_y`` (0 = glava,
   1 = kraj zatka), ``polozaj_x`` (0 = sredina tijela, 1 = rub slike).

Oblik (okruglost) se za grinju ne mjeri, jer je regija krug; za kandidate je u lokalnoj tabeli.

Lokalno (sa imenima izreza): ``<rezultati>/114_kosnica/osobine_regija.csv``; u repo samo sažetak bez imena
(``sazetak``: broj regija, medijani i AUC po osobini).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OSOBINE = ("dL", "da", "db", "dE", "kontrast_L", "precnik", "polozaj_y", "polozaj_x")
PRSTEN = (2, 8)                  # px izlaza: prsten oko regije, od 2 do 8 px od ruba
MIN_IOU = 0.5                    # izrez iz ponovljenog izdvajanja mora se poklapati sa okvirom iz podjele


# ---------- geometrija ----------

def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    h = max(0, min(ay + ah, by + bh) - max(ay, by))
    presjek = w * h
    unija = aw * ah + bw * bh - presjek
    return presjek / unija if unija > 0 else 0.0


def nadji_izrez(izrezi, okvir):
    """Izrez sa okvirom najbližim zadanom (IoU ≥ MIN_IOU) ili None."""
    najbolji = max(izrezi, key=lambda iz: iou(iz.okvir, okvir), default=None)
    if najbolji is None or iou(najbolji.okvir, okvir) < MIN_IOU:
        return None
    return najbolji


def krug_na_izlazu(cx: float, cy: float, r: float, matrica: np.ndarray, skala: float,
                   oblik: tuple[int, int]) -> np.ndarray:
    """Krug (px originalne slike) → bool maska na prevedenoj slici (matrica original → izlaz)."""
    x, y = np.asarray(matrica, float) @ np.array([cx, cy, 1.0])
    maska = np.zeros(oblik, np.uint8)
    cv2.circle(maska, (int(round(x)), int(round(y))), max(1, int(round(r * skala))), 1, -1)
    return maska > 0


# ---------- osobine ----------

def u_lab(slika: np.ndarray) -> np.ndarray:
    """RGB uint8 → CIELAB float (L 0–100, a i b oko 0)."""
    lab = cv2.cvtColor(slika, cv2.COLOR_RGB2LAB).astype(np.float64)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab


def prsten(regija: np.ndarray, unutra: int = PRSTEN[0], van: int = PRSTEN[1]) -> np.ndarray:
    def siri(m, k):
        e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        return cv2.dilate(m.astype(np.uint8), e) > 0
    return siri(regija, van) & ~siri(regija, unutra)


def osobine_regije(lab: np.ndarray, regija: np.ndarray, tijelo: np.ndarray, sve_regije: np.ndarray,
                   van_prstena: np.ndarray | None = None) -> dict:
    """Osobine jedne regije prema tijelu iste pčele (vidi opis modula). Regija bez piksela → NaN.

    ``sve_regije`` se izbacuju iz reference tijela; ``van_prstena`` (zadano: ``sve_regije``) iz prstena
    oko regije – za grinju samo ostale grinje, jer kandidat klasične grane često leži baš na grinji."""
    nan = {k: float("nan") for k in OSOBINE}
    if not regija.any():
        return nan
    ref = tijelo & ~sve_regije
    if ref.sum() < 50:
        ref = tijelo
    if not ref.any():
        return nan
    t = np.median(lab[ref], axis=0)
    m = np.median(lab[regija], axis=0)
    d = m - t
    van = sve_regije if van_prstena is None else van_prstena
    p = prsten(regija) & tijelo & ~van
    kontrast = float(np.median(lab[p][:, 0]) - m[0]) if p.any() else float("nan")
    ys, xs = np.nonzero(regija)
    H, W = regija.shape
    return {"dL": float(d[0]), "da": float(d[1]), "db": float(d[2]), "dE": float(np.linalg.norm(d)),
            "kontrast_L": kontrast, "precnik": float(2 * np.sqrt(regija.sum() / np.pi)),
            "polozaj_y": float(ys.mean() / H), "polozaj_x": float(abs(xs.mean() - W / 2) / (W / 2))}


def regije_pcele(prevod, krugovi: list[tuple[float, float, float]], model: dict, postavke: dict) -> list[dict]:
    """Sve regije jedne prevedene pčele: krugovi grinja i mrlje klasične grane, sa osobinama."""
    from varoa.klasicno.skor_mrlje import koraci_skora

    slika, tijelo = prevod.slika, np.asarray(prevod.maska, bool)
    oblik = slika.shape[:2]
    grinje = [krug_na_izlazu(cx, cy, r, prevod.matrica, prevod.skala, oblik) for cx, cy, r in krugovi]
    mrlje = koraci_skora(slika, postavke, model)["mrlje"]
    sve = np.zeros(oblik, bool)
    for m in grinje + [m["pikseli"] for m in mrlje]:
        sve |= m
    lab = u_lab(slika)
    grinja_ukupno = np.zeros(oblik, bool)
    for g in grinje:
        grinja_ukupno |= g
    kandidati_ukupno = sve & ~grinja_ukupno

    izlaz = [{"vrsta": "grinja", "skor": float("nan"), "odnos_osa": float("nan"),
              **osobine_regije(lab, g, tijelo, sve, grinja_ukupno)} for g in grinje]
    for m in mrlje:
        if not krugovi:
            vrsta = "kandidat"
        elif (m["pikseli"] & grinja_ukupno).any():
            vrsta = "kandidat_na_grinji"
        else:
            vrsta = "kandidat_pored_grinje"
        izlaz.append({"vrsta": vrsta, "skor": m["skor"], "odnos_osa": float(m.get("odnos_osa", float("nan"))),
                      **osobine_regije(lab, m["pikseli"], tijelo, sve, kandidati_ukupno)})
    return izlaz


# ---------- uzorak ----------

def pcele_za_analizu(podjela: list[dict], oznake: dict[str, dict], krugovi: list[dict],
                     dijelovi=("train",), trazi_krug: bool = True) -> list[dict]:
    """Train pčele: sa grinjom (samo one sa bar jednim krugom) i bez grinje (pregled #105 oznaka 0 i
    nasumične provjerene ``n``). Pčele sa ``a`` ili bez kruga se izostavljaju (``trazi_krug=False``: pčele sa
    grinjom ulaze i bez kruga – za procjenu na nivou pčele, npr. val). Svakoj se doda "krugovi"."""
    from varoa.kosnica.oznacavanje import OZNAKE

    po_izrezu: dict[str, list] = {}
    for k in krugovi:
        po_izrezu.setdefault(k["izrez"], [])
        if str(k.get("r", "")) != "":
            po_izrezu[k["izrez"]].append((float(k["cx"]), float(k["cy"]), float(k["r"])))
    izlaz = []
    for r in sorted(podjela, key=lambda r: r["izrez"]):
        if r["dio"] not in dijelovi:
            continue
        if r.get("izvor") == "nasumicno":
            o = oznake.get(r["izrez"], {}).get("oznaka")
            if o == OZNAKE["n"]:
                izlaz.append(dict(r, oznaka=0, krugovi=[]))
            elif o == OZNAKE["v"] and (po_izrezu.get(r["izrez"]) or not trazi_krug):
                izlaz.append(dict(r, oznaka=1, krugovi=po_izrezu.get(r["izrez"], [])))
        elif str(r["oznaka"]) == "1":
            if po_izrezu.get(r["izrez"]) or not trazi_krug:
                izlaz.append(dict(r, oznaka=1, krugovi=po_izrezu.get(r["izrez"], [])))
        else:
            izlaz.append(dict(r, oznaka=0, krugovi=[]))
    return izlaz


def izrezi_pcela(pcele: list[dict], korijen: Path, post_izdvajanja: dict | None = None,
                 preskoceno: dict | None = None, napredak: bool = True):
    """Za svaku pčelu (p, izrez): izdvajanje (#100) na originalu i izrez sa istim okvirom kao u podjeli.
    Pčele bez slike ili bez izreza se preskaču i broje u ``preskoceno``."""
    from PIL import Image

    from varoa.kosnica.izdvajanje import izdvoji_pcele
    from varoa.kosnica.izdvajanje import ucitaj_postavke as pi
    from varoa.kosnica.oznacavanje import procitaj_okvir

    post_izdvajanja = post_izdvajanja or pi()
    preskoceno = {} if preskoceno is None else preskoceno
    preskoceno.setdefault("nema_slike", 0)
    preskoceno.setdefault("nema_izreza", 0)
    po_slici: dict[str, list[dict]] = {}
    for p in pcele:
        po_slici.setdefault(p["original"].replace("\\", "/"), []).append(p)
    for n, (original, lista) in enumerate(sorted(po_slici.items()), 1):
        fajl = Path(korijen) / original
        if not fajl.is_file():
            preskoceno["nema_slike"] += len(lista)
            continue
        with Image.open(fajl) as f:
            slika = np.asarray(f.convert("RGB"))
        izrezi = izdvoji_pcele(slika, post_izdvajanja)
        for p in lista:
            iz = nadji_izrez(izrezi, procitaj_okvir(p["okvir"]))
            if iz is None:
                preskoceno["nema_izreza"] += 1
                continue
            yield p, iz
        if napredak and n % 20 == 0:
            print(f"{n}/{len(po_slici)} slika")


def prevedene(pcele: list[dict], korijen: Path, post_izdvajanja: dict | None = None,
              post_prevoda: dict | None = None, preskoceno: dict | None = None, napredak: bool = True):
    """Za svaku pčelu (p, prevod): ``izrezi_pcela`` pa prevođenje (#101)."""
    from varoa.kosnica.prevodjenje import u_beealarmed
    from varoa.kosnica.prevodjenje import ucitaj_postavke as pp

    post_prevoda = post_prevoda or pp()
    for p, iz in izrezi_pcela(pcele, korijen, post_izdvajanja, preskoceno, napredak):
        yield p, u_beealarmed(iz, post_prevoda)


def analiziraj(pcele: list[dict], korijen: Path, model: dict, postavke: dict,
               post_izdvajanja: dict | None = None, post_prevoda: dict | None = None,
               napredak: bool = True) -> tuple[pd.DataFrame, dict]:
    """Regije svih pčela. Vraća (tabela regija sa kolonom izrez – samo lokalno!, brojevi preskočenih)."""
    preskoceno = {"nema_slike": 0, "nema_izreza": 0}
    redovi = []
    for p, prevod in prevedene(pcele, korijen, post_izdvajanja, post_prevoda, preskoceno, napredak):
        for reg in regije_pcele(prevod, p["krugovi"], model, postavke):
            redovi.append({"izrez": p["izrez"], "dio": p["dio"], "oznaka_pcele": int(p["oznaka"]), **reg})
    kolone = ["izrez", "dio", "oznaka_pcele", "vrsta", "skor", "odnos_osa", *OSOBINE]
    return pd.DataFrame(redovi, columns=kolone), preskoceno


# ---------- sažetak (bez imena – ide u results/) ----------

def auc(pozitivni, negativni) -> float:
    """P(osobina grinje > osobina lažne mrlje), veze 0.5 (Mann–Whitney). 0.5 = ne razlikuje, 0 ili 1 = savršeno."""
    a = np.asarray(pozitivni, float)
    b = np.asarray(negativni, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if not len(a) or not len(b):
        return float("nan")
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def sazetak(regije: pd.DataFrame) -> pd.DataFrame:
    """Po osobini: medijan i kvartili za grinje i za lažne mrlje (kandidati na pčelama bez grinje), AUC
    i "razdvajanje" = |AUC − 0.5| · 2 (0 = nikako, 1 = potpuno)."""
    g = regije[regije.vrsta == "grinja"]
    k = regije[regije.vrsta == "kandidat"]
    redovi = []
    for o in OSOBINE:
        a = auc(g[o], k[o])
        redovi.append({
            "osobina": o, "grinja_n": int(g[o].notna().sum()), "kandidat_n": int(k[o].notna().sum()),
            "grinja_q25": g[o].quantile(0.25), "grinja_medijan": g[o].median(), "grinja_q75": g[o].quantile(0.75),
            "kandidat_q25": k[o].quantile(0.25), "kandidat_medijan": k[o].median(),
            "kandidat_q75": k[o].quantile(0.75), "auc": a, "razdvajanje": abs(a - 0.5) * 2,
        })
    return pd.DataFrame(redovi).round(3)


def brojevi(regije: pd.DataFrame, pcele: list[dict], preskoceno: dict) -> pd.DataFrame:
    """Koliko je pčela i regija ušlo u analizu i koliko grinja je klasična grana uopšte "vidjela"."""
    grinje_pcele = regije[regije.oznaka_pcele == 1].izrez.unique()
    nasla = regije[regije.vrsta == "kandidat_na_grinji"].izrez.unique()
    neg = regije[regije.oznaka_pcele == 0]
    return pd.DataFrame([
        {"mjera": "pcela_sa_grinjom_u_uzorku", "broj": sum(p["oznaka"] == 1 for p in pcele)},
        {"mjera": "pcela_bez_grinje_u_uzorku", "broj": sum(p["oznaka"] == 0 for p in pcele)},
        {"mjera": "preskoceno_nema_slike", "broj": preskoceno["nema_slike"]},
        {"mjera": "preskoceno_nema_izreza", "broj": preskoceno["nema_izreza"]},
        {"mjera": "pcela_sa_grinjom_analizirano", "broj": len(grinje_pcele)},
        {"mjera": "grinja_krugova", "broj": int((regije.vrsta == "grinja").sum())},
        {"mjera": "pcela_sa_grinjom_kandidat_na_grinji", "broj": len(nasla)},
        {"mjera": "pcela_bez_grinje_analizirano", "broj": int(neg.izrez.nunique())},
        {"mjera": "pcela_bez_grinje_sa_bar_jednim_kandidatom",
         "broj": int(neg[neg.vrsta == "kandidat"].izrez.nunique())},
        {"mjera": "kandidata_na_pcelama_bez_grinje", "broj": int((regije.vrsta == "kandidat").sum())},
    ])

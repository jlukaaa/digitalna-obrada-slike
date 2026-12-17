"""Skor mrlje: koliko mrlja maske liči na grinju, iz više osobina zajedno (#92, korak 4).

Umjesto pojedinačnih pragova oblika (površina ≥ …, odnos osa ≤ …, okruglost ≥ …; ``oblik.prolazi``),
svaka mrlja dobije broj od 0 do 1: logistička regresija nad osobinama mrlje (``OSOBINE``), naučena na
train mrljama (grinje označene u #51 naspram mrlja na slikama bez varoe). Skor slike je najveći skor
njenih mrlja (0 ako mrlja nema); slika je "varoa" ako je skor ≥ prag izabran na val dijelu.

Naučeni model (histogram boje iz ``histogram_boje`` + težine osobina + prag) čuva se kao JSON u
``<putanje.modeli>/klasicno_model.json`` (van repoa, kao CNN modeli; ``snimi_model`` / ``ucitaj_model``);
``skor_slike`` radi cijeli niz za jednu sliku.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from varoa.klasicno.histogram_boje import maska_iz_omjera, omjer_slike

OSOBINE = (
    "log_povrsina",        # ln(površina u px)
    "log_povrsina_kv",     # njen kvadrat: dopušta da i premala i prevelika mrlja dobiju nizak skor
    "odnos_osa",           # duža / kraća osa (odsječeno na 10)
    "okruglost",           # 4πA/O²
    "konveksnost",         # površina / površina konveksnog omotača (krakovi u tijelo → nisko)
    "debljina",            # najveća udaljenost od ruba mrlje (px)
    "omjer_srednji",       # prosječan log10 omjer boje u mrlji
    "kontrast",            # omjer_srednji − prosječan omjer u prstenu oko mrlje
)
PRSTEN = 5                 # px: širina prstena oko mrlje za kontrast
MAX_ODNOS = 10.0


def osobine_mrlja(maska: np.ndarray, omjer: np.ndarray, prsten: int = PRSTEN) -> list[dict]:
    """Osobine svih mrlja maske (8-susjedstvo).

    Ulaz:
        maska: > 0 = kandidat (npr. iz ``maska_iz_omjera``).
        omjer: log10 omjer boje istog oblika (``omjer_slike``).
    Izlaz:
        lista rječnika: ključevi ``OSOBINE`` + "povrsina" (px) + "pikseli" (bool maska mrlje, za
        pripisivanje grinjama), redom po oznaci mrlje.
    """
    m = (maska > 0).astype(np.uint8)
    broj, oznake, stat, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    visina, sirina = m.shape
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * prsten + 1, 2 * prsten + 1))
    rezultat = []
    for i in range(1, broj):
        x, y, s, v, povrsina = stat[i]
        x0, y0 = max(x - prsten - 1, 0), max(y - prsten - 1, 0)
        x1, y1 = min(x + s + prsten + 1, sirina), min(y + v + prsten + 1, visina)
        dio = (oznake[y0:y1, x0:x1] == i).astype(np.uint8)
        o = omjer[y0:y1, x0:x1]
        konture, _ = cv2.findContours(dio, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        kontura = max(konture, key=cv2.contourArea)
        obim = cv2.arcLength(kontura, closed=True)
        omotac = cv2.contourArea(cv2.convexHull(kontura))
        ys, xs = np.nonzero(dio)
        if len(xs) >= 2:
            kov = np.cov(np.vstack([xs, ys]).astype(np.float64))
            sv = np.sort(np.linalg.eigvalsh(kov))
            odnos = math.sqrt(sv[1] / sv[0]) if sv[0] > 1e-9 else MAX_ODNOS
        else:
            odnos = 1.0
        prsten_maska = (cv2.dilate(dio, element) > 0) & (dio == 0) & (m[y0:y1, x0:x1] == 0)
        srednji = float(o[dio > 0].mean())
        okolina = float(o[prsten_maska].mean()) if prsten_maska.any() else srednji
        log_p = math.log(int(povrsina))
        pikseli = np.zeros(m.shape, bool)
        pikseli[y0:y1, x0:x1] = dio > 0
        rezultat.append({
            "povrsina": int(povrsina),
            "log_povrsina": log_p,
            "log_povrsina_kv": log_p ** 2,
            "odnos_osa": float(min(odnos, MAX_ODNOS)),
            "okruglost": float(min(4 * math.pi * cv2.contourArea(kontura) / obim ** 2, 1.0)) if obim > 0 else 0.0,
            "konveksnost": float(min(povrsina / omotac, 1.0)) if omotac > 0 else 1.0,
            "debljina": float(cv2.distanceTransform(dio, cv2.DIST_L2, 5).max()),
            "omjer_srednji": srednji,
            "kontrast": srednji - okolina,
            "pikseli": pikseli,
        })
    return rezultat


def u_matricu(mrlje: list[dict]) -> np.ndarray:
    """Osobine mrlja kao matrica (broj mrlja × len(OSOBINE)), redom ``OSOBINE``."""
    return np.array([[m[k] for k in OSOBINE] for m in mrlje], dtype=np.float64).reshape(-1, len(OSOBINE))


def nauci_skor(x: np.ndarray, y: np.ndarray, c: float = 1.0) -> dict:
    """Logistička regresija (standardizovane osobine, balansirane klase) → model kao brojevi.

    Izlaz:
        {"osobine", "srednja", "std", "tezine", "presjek"} – sve liste brojeva (za JSON).
    """
    from sklearn.linear_model import LogisticRegression

    x, y = np.asarray(x, np.float64), np.asarray(y, int)
    if len(np.unique(y)) < 2:
        raise ValueError("Za učenje trebaju i grinje i ne-grinje.")
    srednja, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0
    lr = LogisticRegression(C=c, class_weight="balanced", max_iter=2000).fit((x - srednja) / std, y)
    return {"osobine": list(OSOBINE), "srednja": srednja.tolist(), "std": std.tolist(),
            "tezine": lr.coef_[0].tolist(), "presjek": float(lr.intercept_[0])}


def skor(x: np.ndarray, model: dict) -> np.ndarray:
    """Skor 0–1 za svaku mrlju (red matrice ``x``) iz modela ``nauci_skor``."""
    x = np.asarray(x, np.float64).reshape(-1, len(model["tezine"]))
    z = ((x - np.array(model["srednja"])) / np.array(model["std"])) @ np.array(model["tezine"]) + model["presjek"]
    return 1.0 / (1.0 + np.exp(-z))


def skor_slike_iz_mrlja(mrlje: list[dict], model: dict) -> float:
    """Najveći skor mrlje na slici; 0 ako mrlja nema."""
    return float(skor(u_matricu(mrlje), model).max()) if mrlje else 0.0


# ---------- cijeli niz za jednu sliku, iz snimljenog modela ----------

def snimi_model(fajl: Path, boja: dict, maska: dict, model_skora: dict, prag: float, opis: str = "") -> None:
    """Snimi naučeni model klasične grane kao JSON (samo brojevi, bez imena slika).

    Ulaz:
        boja: model iz ``histogram_boje`` ({"prostor", "nivoa", "log_omjer", ...}).
        maska: {"prag_omjera", "otvaranje", "zatvaranje"} – maska iz omjera boje; ili
            {"kutija": {"h", "s", "v"}, "otvaranje", "zatvaranje"} – pravougaoni opseg (``boja.maska_kandidata``),
            a ``boja`` tada služi samo za osobine boje mrlje.
        model_skora: iz ``nauci_skor``.
        prag: prag skora slike ("varoa" ako je skor ≥ prag).
    """
    podaci = {
        "opis": opis,
        "boja": {"prostor": boja["prostor"], "nivoa": int(boja["nivoa"]),
                 "log_omjer": [round(float(v), 5) for v in boja["log_omjer"]]},
        "maska": {k: ({c: [int(g) for g in v[c]] for c in "hsv"} if k == "kutija"
                      else float(v) if k == "prag_omjera" else int(v)) for k, v in maska.items()},
        "skor": model_skora,
        "prag_slike": float(prag),
    }
    Path(fajl).write_text(json.dumps(podaci, ensure_ascii=False, indent=1), encoding="utf-8")


def ucitaj_model(fajl: Path) -> dict:
    """Učitaj model iz ``snimi_model`` (log_omjer kao numpy niz)."""
    podaci = json.loads(Path(fajl).read_text(encoding="utf-8"))
    podaci["boja"]["log_omjer"] = np.array(podaci["boja"]["log_omjer"], dtype=np.float32)
    return podaci


def koraci_skora(slika: np.ndarray, postavke: dict, model: dict) -> dict:
    """Svi međukoraci niza za jednu originalnu RGB sliku (za prikaz i dijagnozu grešaka).

    Izlaz:
        {"normalizovana" (poslije uklanjanja odsjaja, ako je uključeno), "tijelo", "omjer", "maska",
        "mrlje" (osobine + "skor" za svaku), "skor" (slike)}.
    """
    from varoa.klasicno.lokalni_izgled import ukloni_odsjaj
    from varoa.klasicno.predobrada import normalizuj
    from varoa.klasicno.tijelo import maska_tijela

    norm = postavke["normalizacija"]
    normalizovana = normalizuj(slika, norm)
    tijelo = maska_tijela(normalizovana, norm["referenca_pozadine"], **postavke["maska_tijela"])
    odsjaj = postavke.get("odsjaj") or {}
    if odsjaj.get("ukljuceno"):
        normalizovana = ukloni_odsjaj(normalizovana, **{k: v for k, v in odsjaj.items() if k != "ukljuceno"})
    omjer = omjer_slike(normalizovana, model["boja"])
    m = model["maska"]
    if "kutija" in m:
        from varoa.klasicno.boja import maska_kandidata

        maska = maska_kandidata(normalizovana, tijelo, **m["kutija"], otvaranje=m["otvaranje"],
                                zatvaranje=m["zatvaranje"])
    else:
        maska = maska_iz_omjera(omjer, m["prag_omjera"], tijelo, otvaranje=m["otvaranje"],
                                zatvaranje=m["zatvaranje"])
    lista = osobine_mrlja(maska, omjer)
    skorovi = skor(u_matricu(lista), model["skor"]) if lista else np.zeros(0)
    for mrlja, s_ in zip(lista, skorovi):
        mrlja["skor"] = float(s_)
    return {"normalizovana": normalizovana, "tijelo": tijelo, "omjer": omjer, "maska": maska, "mrlje": lista,
            "skor": float(skorovi.max()) if len(skorovi) else 0.0}


def skor_slike(slika: np.ndarray, postavke: dict, model: dict) -> float:
    """Skor varoe 0–1 za originalnu RGB sliku: normalizacija → tijelo → odsjaj → omjer boje → maska →
    mrlje → najveći skor mrlje. ``postavke`` = configs/klasicno.yaml, ``model`` iz ``ucitaj_model``."""
    return koraci_skora(slika, postavke, model)["skor"]

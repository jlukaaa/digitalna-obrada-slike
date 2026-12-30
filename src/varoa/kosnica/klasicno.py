"""Nova klasična obrada za pčele iz košnice (#114): relativna boja + nekoliko pravila.

Radi na prevedenoj pčeli (#101, BeeAlarmed format, tijelo ~210 px). Sve osobine su **u odnosu na tijelo
iste pčele** (``varoa.kosnica.osobine``), pa ne zavise od apsolutne boje kamere.

Boja grinje (analiza #114, notebook 114_osobine_grinje): crvenija i manje žuta od tijela, pa je mapa
boje ``boja = (a − a_tijela) − (b − b_tijela)`` (CIELAB) – veća vrijednost = sličnije grinji, polen (žut)
dobija nisku vrijednost.

Dva načina pronalaženja kandidata (oba se porede u notebooku 114_nova_klasicna):

- ``"mapa"``: mapa boje zamućena na veličinu grinje (normalizovana konvolucija samo po tijelu), pa
  mrlje gdje je zamućena mapa ≥ ``prag_mape``;
- ``"spajanje"``: mrlje stare klasične grane (``koraci_skora``) spojene ako su bliže od ``r`` px
  (zatvaranje), jer stara grana na grinji nađe samo komadiće.

Skor: kandidat je grinja ako je unutar granica (``Pravila``) za prečnik, boju i kontrast svjetline;
pčela ima varou ako bar jedan kandidat prođe. Granice se biraju na train pčelama (``granice_iz_grinja``).

Izabrane postavke su u ``configs/kosnica_klasicno.yaml`` (``ucitaj_postavke``, ``procijeni``).

**Odluka za košnicu poslije testa (Košnica 6)**: nova grana NE odlučuje. Verzija izabrana na val
(CNN + nova grana, 300 px + CLAHE + izduženost i okruglost) na testu nije potvrdila nijednu od 2 grinje i dala
je 2 lažna "varoa" – pravila naučena na Košnici 1 se ne prenose. Sistem zato radi po ``odluka_kosnica``:
CNN ≥ prag → provjeri ručno, inače nema varoe (bez automatskog "varoa"); nova grana ostaje samo kao pomoć
pri pregledu (prikaz mjesta koja liče na grinju, #104). Stara uloga je ``odluka_cnn_nova`` (za poređenje).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
import pandas as pd

from varoa.konfiguracija import KORIJEN_REPOA
from varoa.kosnica.osobine import osobine_regije, u_lab

FAJL_POSTAVKI = KORIJEN_REPOA / "configs" / "kosnica_klasicno.yaml"

NACINI = ("mapa", "spajanje")


@dataclass
class Pravila:
    """Kandidat je grinja ako je min_precnik ≤ precnik ≤ max_precnik, boja ≥ min_boja i kontrast_L ≤ max_kontrast."""
    min_precnik: float
    max_precnik: float
    min_boja: float
    max_kontrast: float


# ---------- mapa boje ----------

def referenca(lab: np.ndarray, tijelo: np.ndarray) -> np.ndarray:
    """Medijan LAB tijela (3,)."""
    return np.median(lab[tijelo], axis=0)


def mapa_boje(lab: np.ndarray, tijelo: np.ndarray) -> np.ndarray:
    """(a − a_tijela) − (b − b_tijela) po pikselu; van tijela 0."""
    t = referenca(lab, tijelo)
    m = (lab[..., 1] - t[1]) - (lab[..., 2] - t[2])
    return np.where(tijelo, m, 0.0)


def zamuti_po_tijelu(mapa: np.ndarray, tijelo: np.ndarray, sigma: float) -> np.ndarray:
    """Gausovo zamućenje samo po pikselima tijela (normalizovana konvolucija); van tijela 0."""
    t = tijelo.astype(np.float64)
    gore = cv2.GaussianBlur(mapa * t, (0, 0), sigma)
    dole = cv2.GaussianBlur(t, (0, 0), sigma)
    z = np.divide(gore, dole, out=np.zeros_like(gore), where=dole > 1e-6)
    return np.where(tijelo, z, 0.0)


def komponente(maska: np.ndarray, min_px: int = 4) -> list[np.ndarray]:
    n, oznake = cv2.connectedComponents(maska.astype(np.uint8), connectivity=8)
    izlaz = []
    for k in range(1, n):
        m = oznake == k
        if m.sum() >= min_px:
            izlaz.append(m)
    return izlaz


# ---------- kandidati ----------

def kandidati_mapa(lab: np.ndarray, tijelo: np.ndarray, sigma: float, prag_mape: float) -> list[np.ndarray]:
    z = zamuti_po_tijelu(mapa_boje(lab, tijelo), tijelo, sigma)
    return komponente(z >= prag_mape)


def kandidati_spajanje(stare_mrlje: list[np.ndarray], oblik: tuple[int, int], r: int) -> list[np.ndarray]:
    """Stare mrlje (bool maske) spojene zatvaranjem poluprečnika ``r``; regija = zatvorena unija komadića."""
    unija = np.zeros(oblik, np.uint8)
    for m in stare_mrlje:
        unija |= m.astype(np.uint8)
    if r > 0:
        e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        unija = cv2.morphologyEx(unija, cv2.MORPH_CLOSE, e)
    return komponente(unija > 0)


def osobine_kandidata(lab: np.ndarray, tijelo: np.ndarray, regije: list[np.ndarray]) -> list[dict]:
    """Osobine iz ``osobine.osobine_regije`` + "boja" = da − db."""
    sve = np.zeros(tijelo.shape, bool)
    for r in regije:
        sve |= r
    izlaz = []
    for r in regije:
        o = osobine_regije(lab, r, tijelo, sve)
        o["boja"] = o["da"] - o["db"]
        izlaz.append(o)
    return izlaz


def kandidati(slika: np.ndarray, tijelo: np.ndarray, nacin: str, parametar: dict,
              stare_mrlje: list[np.ndarray] | None = None) -> tuple[list[np.ndarray], list[dict]]:
    """Regije i osobine kandidata jedne prevedene pčele za ``nacin`` ("mapa" ili "spajanje")."""
    lab = u_lab(slika)
    tijelo = np.asarray(tijelo, bool)
    if not tijelo.any():
        return [], []
    if nacin == "mapa":
        regije = kandidati_mapa(lab, tijelo, parametar["sigma"], parametar["prag_mape"])
    elif nacin == "spajanje":
        if stare_mrlje is None:
            raise ValueError("Za 'spajanje' trebaju mrlje stare klasične grane.")
        regije = kandidati_spajanje(stare_mrlje, tijelo.shape, parametar["r"])
    else:
        raise ValueError(f"Nepoznat način '{nacin}'.")
    return regije, osobine_kandidata(lab, tijelo, regije)


# ---------- pravila ----------

def prolazi(tabela: pd.DataFrame, p: Pravila) -> pd.Series:
    """Za svaki red (kandidat) da li prolazi pravila."""
    return ((tabela.precnik >= p.min_precnik) & (tabela.precnik <= p.max_precnik)
            & (tabela.boja >= p.min_boja) & (tabela.kontrast_L <= p.max_kontrast))


def granice_iz_grinja(grinje: pd.DataFrame, rezerva: float = 0.0) -> Pravila:
    """Najuže granice koje obuhvate sve date kandidate-grinje (jedan red po grinji), proširene za
    ``rezerva`` × raspon osobine (0 = najuže)."""
    def raspon(x):
        return float(x.max() - x.min()) if len(x) > 1 else abs(float(x.iloc[0])) or 1.0
    pr, b, k = grinje.precnik, grinje.boja, grinje.kontrast_L
    return Pravila(
        min_precnik=float(pr.min() - rezerva * raspon(pr)), max_precnik=float(pr.max() + rezerva * raspon(pr)),
        min_boja=float(b.min() - rezerva * raspon(b)), max_kontrast=float(k.max() + rezerva * raspon(k)),
    )


def odluka_pcele(tabela: pd.DataFrame, p: Pravila, kolona_pcele: str = "pcela") -> pd.Series:
    """Po pčeli: True ako bar jedan njen kandidat prođe pravila."""
    t = tabela.assign(prolazi=prolazi(tabela, p))
    return t.groupby(kolona_pcele).prolazi.any()


def pravila_u_red(p: Pravila) -> dict:
    return {k: round(v, 3) for k, v in asdict(p).items()}


# ---------- izabrana obrada i odluka za košnicu ----------

def ucitaj_postavke(fajl=None) -> dict:
    import yaml

    with open(fajl or FAJL_POSTAVKI, encoding="utf-8") as f:
        return yaml.safe_load(f)


def pravila_iz_postavki(postavke: dict) -> Pravila:
    return Pravila(**{k: float(v) for k, v in postavke["pravila"].items()})


def procijeni(slika: np.ndarray, tijelo: np.ndarray, postavke: dict | None = None) -> dict:
    """Nova grana na jednoj prevedenoj pčeli: {"varoa": bool, "kandidati": [{osobine..., "okvir", "prolazi"}]},
    kandidati koji prolaze prvi, pa po boji opadajuće."""
    p = postavke or ucitaj_postavke()
    if p["nacin"] != "mapa":
        raise ValueError("Izabrana obrada radi samo sa nacin: mapa.")
    regije, osb = kandidati(slika, tijelo, "mapa", {"sigma": p["sigma"], "prag_mape": p["prag_mape"]})
    if not regije:
        return {"varoa": False, "kandidati": []}
    t = pd.DataFrame(osb)
    ok = prolazi(t, pravila_iz_postavki(p)).to_numpy().copy()
    if p.get("oblik"):
        lab = u_lab(slika)
        tij = np.asarray(tijelo, bool)
        for i, r in enumerate(regije):
            ob = osobine_oblika(lab, r, tij)
            osb[i].update(ob)
            ok[i] = ok[i] and prolazi_oblik(ob, p["oblik"])
    lista = [{**o, "okvir": tuple(int(v) for v in cv2.boundingRect(r.astype(np.uint8))), "prolazi": bool(k)}
             for r, o, k in zip(regije, osb, ok)]
    lista.sort(key=lambda c: (not c["prolazi"], -c["boja"]))
    return {"varoa": bool(ok.any()), "kandidati": lista}


def prolazi_oblik(osobine: dict, granice: dict) -> bool:
    """Granice oblika: ključevi "max_<osobina>" ili "min_<osobina>" (npr. max_odnos_osa, min_sjaj)."""
    for k, v in granice.items():
        smjer, ime = k.split("_", 1)
        x = osobine.get(ime, float("nan"))
        if not np.isfinite(x) or (smjer == "max" and x > v) or (smjer == "min" and x < v):
            return False
    return True


def varijanta(postavke: dict, ime: str | None = None) -> dict | None:
    """Postavke jedne varijante: None/"osnovna" = glavne postavke (210 px, bez predobrade); inače
    ``postavke["varijante"][ime]`` dopunjeno glavnim. None ako varijanta još nema pravila (nije podešena)."""
    if ime in (None, "osnovna"):
        return {"duzina_tijela": 210, "predobrada": [], **postavke}
    v = {**postavke, **postavke.get("varijante", {}).get(ime, {})}
    return v if v.get("pravila") else None


def pripremi_izrez(izrez, postavke_varijante: dict, post_prevoda: dict | None = None):
    """Izrez iz #100 → (slika, tijelo) za datu varijantu: prevođenje na ``duzina_tijela`` i predobrada."""
    from varoa.kosnica.prevodjenje import u_beealarmed
    from varoa.kosnica.prevodjenje import ucitaj_postavke as pp

    v = postavke_varijante
    pr = u_beealarmed(izrez, postavke_prevoda_za(int(v["duzina_tijela"]), post_prevoda or pp()))
    tijelo = np.asarray(pr.maska, bool)
    return predobradi(pr.slika, tijelo, v.get("predobrada") or [], v["duzina_tijela"] / 210), tijelo


def procijeni_izrez(izrez, postavke_varijante: dict, post_prevoda: dict | None = None) -> bool:
    """Nova grana za izrez iz #100 u datoj varijanti (``pripremi_izrez`` pa ``procijeni``)."""
    slika, tijelo = pripremi_izrez(izrez, postavke_varijante, post_prevoda)
    return procijeni(slika, tijelo, postavke_varijante)["varoa"]


def odluka_cnn_nova(p_cnn: float, prag_cnn: float, nova_varoa: bool) -> str:
    """Uloga provjerena u #114 (za poređenje): CNN da i nova grana da → varoa; CNN da i nova ne → provjeri
    ručno; CNN ne → nema varoe. Na testu (Košnica 6) nije potvrdila nijednu grinju – ne koristi se u sistemu."""
    from varoa.fuzija import NEMA, PROVJERI, VAROA

    if p_cnn < prag_cnn:
        return NEMA
    return VAROA if nova_varoa else PROVJERI


def odluka_kosnica(p_cnn: float, prag_cnn: float) -> str:
    """Odluka za pčelu iz košnice (#114, poslije testa): CNN ≥ prag → provjeri ručno, inače nema varoe.
    Automatskog "varoa" nema – nijedna verzija nema dovoljnu preciznost na našoj kameri."""
    from varoa.fuzija import NEMA, PROVJERI

    return PROVJERI if p_cnn >= prag_cnn else NEMA


# ---------- predobrada (eksperiment #114, notebook 114_predobrada) ----------

PREDOBRADE = ("clahe", "sum", "flatfield", "ostrina", "saturacija", "kontrast", "gama")


def _l_kanal(slika: np.ndarray):
    lab = cv2.cvtColor(slika, cv2.COLOR_RGB2LAB)
    return lab, lab[..., 0]


def predobradi(slika: np.ndarray, tijelo: np.ndarray, koraci, faktor: float = 1.0) -> np.ndarray:
    """Predobrada prevedene pčele (RGB uint8), koraci redom. ``faktor`` = dužina tijela / 210 (veličine
    filtera se skaliraju sa rezolucijom).

    - "clahe": CLAHE na L (clipLimit 2, pločice ~26 px pri 210 px);
    - "sum": bilateralni filter (sigmaColor 25, sigmaSpace 2 px pri 210 px) – briše šum, čuva rubove;
    - "flatfield": L podijeljen zamućenim L tijela (σ 0,15 × dužina tijela), pomnožen medijanom L tijela;
    - "ostrina": unsharp mask na L (σ 1 px pri 210 px, jačina 1);
    - "saturacija": a i b × 1,5 oko neutralne (globalno);
    - "kontrast": L × 1,5 oko medijana L tijela (globalno);
    - "gama": L' = 255 · (L/255)^0,7 (posvijetli tamne dijelove, nelinearno).
    """
    t = np.asarray(tijelo, bool)
    out = slika.copy()
    for k in koraci:
        if k == "clahe":
            lab, L = _l_kanal(out)
            ploca = max(2, round(out.shape[0] / (26 * faktor)))
            lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(ploca, max(1, ploca // 2))).apply(L)
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        elif k == "sum":
            out = cv2.bilateralFilter(out, d=0, sigmaColor=25, sigmaSpace=2 * faktor)
        elif k == "flatfield":
            lab, L = _l_kanal(out)
            if t.any():
                Lf = L.astype(np.float64)
                z = zamuti_po_tijelu(Lf, t, 0.15 * 210 * faktor)
                med = float(np.median(Lf[t]))
                novo = np.where(t & (z > 1), Lf / np.maximum(z, 1) * med, Lf)
                lab[..., 0] = np.clip(novo, 0, 255).astype(np.uint8)
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        elif k == "ostrina":
            lab, L = _l_kanal(out)
            Lf = L.astype(np.float64)
            lab[..., 0] = np.clip(Lf + 1.0 * (Lf - cv2.GaussianBlur(Lf, (0, 0), 1.0 * faktor)), 0, 255).astype(np.uint8)
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        elif k == "saturacija":
            lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float64)
            lab[..., 1:] = 128 + 1.5 * (lab[..., 1:] - 128)
            out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        elif k == "kontrast":
            lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float64)
            med = float(np.median(lab[..., 0][t])) if t.any() else 128.0
            lab[..., 0] = med + 1.5 * (lab[..., 0] - med)
            out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        elif k == "gama":
            lab, L = _l_kanal(out)
            lab[..., 0] = np.clip(255 * (L / 255.0) ** 0.7, 0, 255).astype(np.uint8)
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            raise ValueError(f"Nepoznata predobrada '{k}'.")
    return out


def postavke_prevoda_za(duzina: int, osnovne: dict) -> dict:
    """Postavke prevođenja (#101) za drugu rezoluciju: tijelo ``duzina`` px, izlaz srazmjerno veći."""
    f = duzina / osnovne["duzina_tijela"]
    return {**osnovne, "duzina_tijela": duzina, "sirina": round(osnovne["sirina"] * f),
            "visina": round(osnovne["visina"] * f)}


# ---------- oblik i sjaj (analiza #114, notebook 114_oblik) ----------

OSOBINE_OBLIKA = ("odnos_osa", "solidnost", "okruglost", "ostrina_ruba", "sjaj")


def osobine_oblika(lab: np.ndarray, regija: np.ndarray, tijelo: np.ndarray) -> dict:
    """Oblik i sjaj jedne regije:

    - ``odnos_osa``: duža / kraća osa (1 = krug);
    - ``solidnost``: površina / površina konveksnog omotača (1 = bez udubljenja);
    - ``okruglost``: 4π · površina / obim² (1 = krug, manje = nazubljen ili izdužen obris);
    - ``ostrina_ruba``: medijan gradijenta L na rubu regije / medijan gradijenta L tijela (> 1 = rub oštriji
      od prosjeka tijela);
    - ``sjaj``: 98. percentil L regije − medijan L regije (svijetla tačka unutra, CIELAB L).
    """
    nan = {k: float("nan") for k in OSOBINE_OBLIKA}
    m = regija.astype(np.uint8)
    if m.sum() < 5:
        return nan
    konture, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    k = max(konture, key=cv2.contourArea)
    pov = float(m.sum())
    obim = cv2.arcLength(k, True)
    omotac = cv2.contourArea(cv2.convexHull(k))
    ys, xs = np.nonzero(m)
    sv = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([xs, ys]).astype(np.float64))))
    odnos = float(np.sqrt(sv[1] / sv[0])) if sv[0] > 1e-9 else 10.0
    L = lab[..., 0]
    gx, gy = cv2.Sobel(L, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_64F, 0, 1, ksize=3)
    g = np.hypot(gx, gy)
    e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    rub = (cv2.dilate(m, e) > 0) & ~(cv2.erode(m, e) > 0)
    t = np.asarray(tijelo, bool)
    g_tijela = float(np.median(g[t])) if t.any() else 1.0
    pov_k = cv2.contourArea(k)
    return {"odnos_osa": min(odnos, 10.0), "solidnost": float(min(1.0, pov_k / omotac)) if omotac > 0 else 1.0,
            "okruglost": float(min(1.0, 4 * np.pi * pov / obim**2)) if obim > 0 else 0.0,
            "ostrina_ruba": float(np.median(g[rub]) / max(g_tijela, 1e-6)),
            "sjaj": float(np.percentile(L[m > 0], 98) - np.median(L[m > 0]))}

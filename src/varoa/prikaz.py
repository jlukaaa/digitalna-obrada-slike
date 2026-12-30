"""Prikaz kandidata klasične grane i objašnjenje odluke za interfejs (#104).

Na slici pčele u BeeAlarmed formatu (izlaz #101, ulaz #102) iscrtavaju se mrlje kandidata klasične grane,
bojom po skoru, uz kratak opis najjačeg kandidata i objašnjenje odluke fuzije – posebno za "provjeri
ručno": koja grana kaže da, a koja ne.

``Analiza`` iz #102 za kandidate nosi samo skor i okvir; obris, površina i okruglost se dobiju ponovnim
pozivom ``koraci_skora`` (isti model i postavke, pa isti skor) – #102 se ne mijenja.

Boje (RGB): žuto = skor < 0,5, narandžasto = 0,5 do praga klasične grane, crveno = ≥ prag (0,93,
``configs/fuzija.yaml``); najjači kandidat je deblji i ima upisan skor.

**Slike iz košnice** (``prikazi_kosnicu``): odluka je po #114 (CNN ≥ prag → provjeri ručno, inače nema varoe),
pa se stara klasična grana ne crta. Na pčelama za ručnu provjeru crtaju se mjesta koja nova klasična grana
(#114, varijanta iz ``izabrana_verzija`` u ``configs/kosnica_klasicno.yaml``) proglasi sličnim grinji – kao
**pomoć pri pregledu, ne odluka**: na drugoj košnici (Košnica 6) ta mjesta nisu potvrdila nijednu grinju.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PRAG_KANDIDATA = 0.5                  # ispod: slab kandidat (žuto)
ZUTA, NARANDZASTA, CRVENA = (255, 220, 0), (255, 140, 0), (230, 0, 0)


@dataclass
class Prikaz:
    """Sve što interfejs prikazuje za jednu pčelu."""
    slika: np.ndarray            # RGB uint8, slika pčele uvećana ``uvecanje`` puta, sa ucrtanim kandidatima
    tekst: str                   # objašnjenje odluke (+ opis najjačeg kandidata, + napomena za nepogodnu)
    najbolji: dict | None        # {"skor", "povrsina", "okruglost", "okvir"} najjačeg kandidata ili None
    kandidati: list[dict]        # isti ključevi za sve kandidate, najjači prvi


def boja_skora(skor: float, prag_klasicno: float) -> tuple[int, int, int]:
    if skor >= prag_klasicno:
        return CRVENA
    return NARANDZASTA if skor >= PRAG_KANDIDATA else ZUTA


def mrlje_za_prikaz(slika: np.ndarray, modeli) -> list[dict]:
    """Kandidati klasične grane sa obrisom i osobinama, najjači prvi.

    Izlaz: lista {"skor", "povrsina", "okruglost", "okvir" (x, y, w, h), "pikseli" (bool maska)}.
    """
    from varoa.klasicno.skor_mrlje import koraci_skora

    k = koraci_skora(slika, modeli.postavke_klasicno, modeli.klasicno)
    mrlje = [{"skor": float(m["skor"]), "povrsina": int(m["povrsina"]), "okruglost": float(m["okruglost"]),
              "okvir": tuple(int(v) for v in cv2.boundingRect(m["pikseli"].astype(np.uint8))),
              "pikseli": m["pikseli"]} for m in k["mrlje"]]
    return sorted(mrlje, key=lambda m: m["skor"], reverse=True)


def _broj(x: float, decimala: int = 2) -> str:
    return f"{x:.{decimala}f}".replace(".", ",")


def _poredi(x: float, prag: float) -> str:
    """"0,83 ≥ 0,72"; ako se na dvije decimale ne vidi razlika, sa više decimala ("0,7201 < 0,7206")."""
    znak = "≥" if x >= prag else "<"
    for d in (2, 3, 4):
        if _broj(x, d) != _broj(prag, d):
            break
    return f"{_broj(x, d)} {znak} {_broj(prag, d)}"


def nacrtaj_kandidate(slika: np.ndarray, mrlje: list[dict], prag_klasicno: float, uvecanje: int = 2) -> np.ndarray:
    """Slika uvećana ``uvecanje`` puta sa obrisima mrlja (boja po skoru); najjača (prva) deblja, sa skorom.

    Bez kandidata vraća samo uvećanu sliku.
    """
    h, w = slika.shape[:2]
    crtez = cv2.resize(slika, (w * uvecanje, h * uvecanje), interpolation=cv2.INTER_LINEAR)
    for i, m in reversed(list(enumerate(mrlje))):                      # najjača se crta zadnja (preko ostalih)
        konture, _ = cv2.findContours(m["pikseli"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        konture = [(c * uvecanje + uvecanje // 2).astype(np.int32) for c in konture]
        cv2.drawContours(crtez, konture, -1, boja_skora(m["skor"], prag_klasicno), 3 if i == 0 else 1,
                         lineType=cv2.LINE_AA)
    if mrlje:
        x, y, _, _ = mrlje[0]["okvir"]
        tacka = (x * uvecanje, max(14, y * uvecanje - 4))
        for debljina, boja in ((3, (255, 255, 255)), (1, boja_skora(mrlje[0]["skor"], prag_klasicno))):
            cv2.putText(crtez, _broj(mrlje[0]["skor"]), tacka, cv2.FONT_HERSHEY_SIMPLEX, 0.45, boja, debljina,
                        cv2.LINE_AA)
    return crtez


def opis_najboljeg(mrlje: list[dict]) -> str:
    if not mrlje:
        return "Klasična grana nije našla nijednog kandidata."
    m = mrlje[0]
    return (f"Najjači kandidat: površina {m['povrsina']} px, okruglost {_broj(m['okruglost'])}, "
            f"skor {_broj(m['skor'])} (od {len(mrlje)} kandidata).")


def objasnjenje(analiza, prag_cnn: float, prag_klasicno: float, prag_sigurnog_cnn: float | None = None) -> str:
    """Rečenica koja kaže zašto je odluka takva; za "provjeri ručno" – koja grana kaže da, a koja ne."""
    from varoa.fuzija import NEMA, PROVJERI, VAROA

    cnn_da = analiza.p_cnn >= prag_cnn
    kl_da = analiza.skor_klasicno >= prag_klasicno
    p = f"p = {_poredi(analiza.p_cnn, prag_cnn)}"
    s = f"skor {_poredi(analiza.skor_klasicno, prag_klasicno)}"
    if analiza.odluka == VAROA:
        if not kl_da and prag_sigurnog_cnn is not None:
            return (f"Varoa: CNN je siguran (p = {_broj(analiza.p_cnn)} ≥ {_broj(prag_sigurnog_cnn)}), iako "
                    f"klasična grana ne nalazi mrlju boje varoe ({s}).")
        return f"Varoa: obje grane vide varou (CNN {p}; klasična grana {s})."
    if analiza.odluka == NEMA:
        return f"Nema varoe: nijedna grana ne vidi varou (CNN {p}; klasična grana {s})."
    if analiza.odluka == PROVJERI:
        if cnn_da:
            return (f"Provjeri ručno: CNN vidi varou ({p}), a klasična grana ne nalazi mrlju boje varoe ({s}). "
                    f"Pogledaj cijelu pčelu – CNN ne pokazuje mjesto.")
        return (f"Provjeri ručno: klasična grana nalazi mrlju boje varoe ({s}, označena crveno), a CNN ne vidi "
                f"varou ({p}). Pogledaj označenu mrlju.")
    raise ValueError(f"Nepoznata odluka '{analiza.odluka}'.")


def prikazi(slika: np.ndarray, analiza, modeli, uvecanje: int = 2) -> Prikaz:
    """Slika sa kandidatima i tekst za jednu pčelu: ``analiza`` iz ``analiziraj_pcelu`` za istu sliku."""
    f = modeli.fuzija
    mrlje = mrlje_za_prikaz(slika, modeli)
    tekst = [objasnjenje(analiza, modeli.meta["prag"], f["prag_klasicno"], f.get("prag_sigurnog_cnn")),
             opis_najboljeg(mrlje)]
    if not analiza.pogodna:
        tekst.append(f"Napomena: pčela zauzima samo {analiza.udio_tijela:.0%} slike – rezultat je nepouzdan.")
    kandidati = [{k: m[k] for k in ("skor", "povrsina", "okruglost", "okvir")} for m in mrlje]
    return Prikaz(nacrtaj_kandidate(slika, mrlje, f["prag_klasicno"], uvecanje), "\n".join(tekst),
                  kandidati[0] if kandidati else None, kandidati)


# ---------- slike iz košnice (#114) ----------

LJUBICASTA = (200, 0, 200)            # mjesta nove grane – druga boja od odluka (zeleno/narandžasto/crveno)
VISINA_PRIKAZA = 600                  # px; pčele iz košnice se prikazuju iste visine (210 px ×2 ≈ 300 px ×1,4)
NAPOMENA_POMOCI = ("Nova klasična grana (pomoć pri pregledu, nije odluka): {n}. Na drugoj košnici (Košnica 6) "
                   "ova mjesta nisu potvrdila nijednu grinju (#114).")


def objasnjenje_kosnice(p_cnn: float, prag_cnn: float) -> str:
    """Odluka za pčelu iz košnice po #114."""
    if p_cnn >= prag_cnn:
        return (f"Provjeri ručno: CNN vidi varou (p = {_poredi(p_cnn, prag_cnn)}). Na našoj kameri CNN često "
                f"griješi, pa sistem ne kaže \"varoa\" sam – pogledaj pčelu.")
    return f"Nema varoe: CNN ne vidi varou (p = {_poredi(p_cnn, prag_cnn)})."


def _varijanta_prikaza(postavke: dict) -> dict:
    """Varijanta nove grane za prikaz: ona iz ``izabrana_verzija`` ("cnn_<ime>"), inače osnovna."""
    from varoa.kosnica.klasicno import varijanta

    ime = str(postavke.get("izabrana_verzija", ""))
    v = varijanta(postavke, ime[4:] if ime.startswith("cnn_") else None)
    return v or varijanta(postavke)


def mjesta_nove_grane(izrez, postavke: dict | None = None, post_prevoda: dict | None = None):
    """Prevedena pčela (bez predobrade, za crtanje) i mjesta koja nova grana proglasi sličnim grinji.

    Vraća (slika RGB uint8, lista {"okvir" (x, y, w, h), "precnik", "boja", ...} u koordinatama te slike).
    """
    from varoa.kosnica import klasicno as nk
    from varoa.kosnica.prevodjenje import u_beealarmed
    from varoa.kosnica.prevodjenje import ucitaj_postavke as pp

    v = _varijanta_prikaza(postavke or nk.ucitaj_postavke())
    pr = u_beealarmed(izrez, nk.postavke_prevoda_za(int(v["duzina_tijela"]), post_prevoda or pp()))
    tijelo = np.asarray(pr.maska, bool)
    za_trazenje = nk.predobradi(pr.slika, tijelo, v.get("predobrada") or [], v["duzina_tijela"] / 210)
    r = nk.procijeni(za_trazenje, tijelo, v)
    return pr.slika, [k for k in r["kandidati"] if k["prolazi"]]


def nacrtaj_mjesta(slika: np.ndarray, mjesta: list[dict], visina: int = VISINA_PRIKAZA) -> np.ndarray:
    """Slika uvećana na ``visina`` px sa krugom oko svakog mjesta (ljubičasto)."""
    f = visina / slika.shape[0]
    crtez = cv2.resize(slika, (max(1, round(slika.shape[1] * f)), visina), interpolation=cv2.INTER_LINEAR)
    for m in mjesta:
        x, y, w, h = m["okvir"]
        centar = (round((x + w / 2) * f), round((y + h / 2) * f))
        cv2.circle(crtez, centar, round(max(w, h) * f / 2 + 6), LJUBICASTA, 2, lineType=cv2.LINE_AA)
    return crtez


def prikazi_kosnicu(pcela, prag_cnn: float, postavke: dict | None = None,
                    post_prevoda: dict | None = None) -> Prikaz:
    """Prikaz pčele iz košnice (``interfejs.Pcela`` sa izrezom, prevodom i analizom).

    "provjeri ručno": prevedena pčela sa ucrtanim mjestima nove grane + objašnjenje i napomena;
    "nema varoe": samo prevedena pčela i objašnjenje (nova grana se ne računa).
    """
    from varoa.fuzija import PROVJERI

    a = pcela.analiza
    tekst = [objasnjenje_kosnice(a.p_cnn, prag_cnn)]
    if a.odluka != PROVJERI:
        return Prikaz(nacrtaj_mjesta(pcela.prevod.slika, []), tekst[0], None, [])
    slika, mjesta = mjesta_nove_grane(pcela.izrez, postavke, post_prevoda)
    n = (f"{len(mjesta)} {'mjesto liči' if len(mjesta) == 1 else 'mjesta liče'} na grinju (ljubičasti krug)"
         if mjesta else "nijedno mjesto ne liči na grinju")
    tekst.append(NAPOMENA_POMOCI.format(n=n))
    kandidati = [{k: m[k] for k in ("okvir", "precnik", "boja")} for m in mjesta]
    return Prikaz(nacrtaj_mjesta(slika, mjesta), "\n".join(tekst), kandidati[0] if kandidati else None, kandidati)

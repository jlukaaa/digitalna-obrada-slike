"""Oblik kandidata za varou (#54): mrlje iz maske kandidata → osobine oblika → filtriranje.

Za svaku mrlju (povezanu komponentu maske iz ``maska_kandidata``):

- ``povrsina``: broj piksela mrlje;
- ``obim``: dužina vanjske konture (``cv2.arcLength``);
- ``okruglost``: 4πA / O², sa površinom i obimom istog poligona konture, pa je uvijek ≤ 1
  (1 = savršen krug; zbog piksela je i nacrtan krug oko 0,9);
- ``odnos_osa``: duža / kraća osa elipse istih momenata (1 = okruglo, 6 = izduženo 6 : 1);
- ``solidnost``: površina konture / površina konveksnog omotača (1 = bez udubljenja).

Filter odbacuje premale, prevelike i previše izdužene mrlje; granice su u
``configs/klasicno.yaml`` (``oblik``). Grinja je okrugla (oko 24 × 22 px, #51), ali njena mrlja u
maski nije: maska pokrije oko 3/4 grinje i spoji se sa okolnim pikselima, pa je mrlja grinje
nepravilna (izmjereno u #54). Zato je glavni filter površina, a odnos osa je labav.
Najbolji kandidat je najveća mrlja koja prođe filter.

``osobine_slike`` vraća brojeve za fuziju, za svaku sliku isti skup ključeva (``KLJUCEVI``);
kad nema kandidata, sve osobine najboljeg kandidata su 0.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

KLJUCEVI = ("broj_kandidata", "povrsina_najboljeg", "okruglost_najboljeg", "udio_boje_varoe")


def odnos_osa(tacke_y: np.ndarray, tacke_x: np.ndarray) -> float:
    """Duža / kraća osa elipse sa istim drugim momentima kao skup piksela.

    Ulaz:
        tacke_y, tacke_x: koordinate piksela mrlje.
    Izlaz:
        odnos ≥ 1; ``inf`` ako je mrlja tanka linija (kraća osa 0).
    """
    if len(tacke_x) < 2:
        return 1.0
    kov = np.cov(np.vstack([tacke_x, tacke_y]).astype(np.float64))
    sopstvene = np.linalg.eigvalsh(kov)                  # rastuće: [manja, veća]
    if sopstvene[0] <= 1e-12:
        return math.inf
    return float(math.sqrt(sopstvene[1] / sopstvene[0]))


def osobine_mrlje(mrlja: np.ndarray) -> dict:
    """Osobine oblika jedne mrlje.

    Ulaz:
        mrlja: bool maska sa jednom povezanom mrljom.
    Izlaz:
        {"povrsina", "obim", "okruglost", "odnos_osa", "solidnost", "centar" (x, y), "kontura"}.
    """
    mrlja_u8 = mrlja.astype(np.uint8)
    konture, _ = cv2.findContours(mrlja_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    kontura = max(konture, key=cv2.contourArea)
    povrsina_poligona = cv2.contourArea(kontura)
    obim = cv2.arcLength(kontura, closed=True)
    okruglost = 4 * math.pi * povrsina_poligona / obim ** 2 if obim > 0 else 0.0
    omotac = cv2.contourArea(cv2.convexHull(kontura))
    ys, xs = np.nonzero(mrlja)
    return {
        "povrsina": int(len(xs)),
        "obim": float(obim),
        "okruglost": float(min(okruglost, 1.0)),
        "odnos_osa": odnos_osa(ys, xs),
        "solidnost": float(povrsina_poligona / omotac) if omotac > 0 else 0.0,
        "centar": (float(xs.mean()), float(ys.mean())),
        "kontura": kontura,
    }


def mrlje(maska: np.ndarray) -> list[dict]:
    """Sve mrlje maske sa osobinama, bez filtriranja (8-susjedstvo), od najveće.

    Ulaz:
        maska: > 0 = piksel kandidata (npr. iz ``maska_kandidata``).
    Izlaz:
        lista rječnika iz ``osobine_mrlje``.
    """
    broj, oznake = cv2.connectedComponents((maska > 0).astype(np.uint8), connectivity=8)
    rezultat = [osobine_mrlje(oznake == i) for i in range(1, broj)]
    return sorted(rezultat, key=lambda m: m["povrsina"], reverse=True)


def prolazi(m: dict, min_povrsina: int = 200, max_povrsina: int = 3100, max_odnos_osa: float = 3.5,
            min_okruglost: float = 0.0) -> bool:
    """Da li mrlja oblikom liči na grinju (granice uključene; ``min_okruglost`` 0 = bez uslova)."""
    return (min_povrsina <= m["povrsina"] <= max_povrsina and m["odnos_osa"] <= max_odnos_osa
            and m["okruglost"] >= min_okruglost)


def kandidati(maska: np.ndarray, min_povrsina: int = 200, max_povrsina: int = 3100,
              max_odnos_osa: float = 3.5, min_okruglost: float = 0.0) -> list[dict]:
    """Mrlje koje oblikom liče na grinju.

    Ulaz:
        maska: iz ``maska_kandidata`` (> 0 = kandidat).
        min_povrsina, max_povrsina: dozvoljena površina u px.
        max_odnos_osa: najveći odnos duže i kraće ose (1 = krug).
        min_okruglost: najmanja okruglost (0 = bez uslova).
    Izlaz:
        lista rječnika iz ``osobine_mrlje`` (samo mrlje koje prođu filter), od najveće.
    """
    return [m for m in mrlje(maska) if prolazi(m, min_povrsina, max_povrsina, max_odnos_osa, min_okruglost)]


def najbolji(lista: list[dict]) -> dict | None:
    """Najveći kandidat (po površini).

    Najveća mrlja je na 23 od 30 slika sa varoom baš grinja, a najokruglija samo na 8 (#54).

    Izlaz:
        rječnik kandidata ili None ako je lista prazna.
    """
    if not lista:
        return None
    return max(lista, key=lambda m: m["povrsina"])


def koraci(slika: np.ndarray, postavke: dict | None = None) -> dict:
    """Cijeli niz klasične grane za jednu sliku.

    Ulaz:
        slika: originalna RGB slika, uint8.
        postavke: cijeli ``configs/klasicno.yaml``; None = učitaj.
    Izlaz:
        {"normalizovana", "tijelo", "boja" (maska kandidata po boji), "kandidati" (lista)}.
        Ako je ``odsjaj.ukljuceno``, maska boje se pravi na slici bez odsjaja (``ukloni_odsjaj``).
    """
    from varoa.klasicno.boja import maska_kandidata
    from varoa.klasicno.lokalni_izgled import ukloni_odsjaj
    from varoa.klasicno.predobrada import normalizuj, ucitaj_postavke
    from varoa.klasicno.tijelo import maska_tijela

    if postavke is None:
        postavke = ucitaj_postavke()
    norm = postavke["normalizacija"]
    oblik = postavke["oblik"]

    normalizovana = normalizuj(slika, norm)
    tijelo = maska_tijela(normalizovana, norm["referenca_pozadine"], **postavke["maska_tijela"])
    za_boju = normalizovana
    odsjaj = postavke.get("odsjaj") or {}
    if odsjaj.get("ukljuceno"):
        za_boju = ukloni_odsjaj(normalizovana, **{k: v for k, v in odsjaj.items() if k != "ukljuceno"})
    boja = maska_kandidata(za_boju, tijelo, **postavke["boja_varoe"])
    return {"normalizovana": normalizovana, "tijelo": tijelo, "boja": boja,
            "kandidati": kandidati(boja, **oblik)}


def osobine_slike(slika: np.ndarray, postavke: dict | None = None) -> dict:
    """Brojevi za fuziju: uvijek isti ključevi (``KLJUCEVI``), i kad nema kandidata.

    Ulaz:
        slika: originalna RGB slika, uint8 (normalizacija i maske se rade ovdje).
        postavke: cijeli ``configs/klasicno.yaml``; None = učitaj.
    Izlaz:
        broj_kandidata: mrlje koje prođu filter oblika;
        povrsina_najboljeg, okruglost_najboljeg: najbolji kandidat (0 ako ga nema);
        udio_boje_varoe: pikseli maske po boji (prije filtera oblika) / pikseli tijela.
    """
    if postavke is None:
        from varoa.klasicno.predobrada import ucitaj_postavke
        postavke = ucitaj_postavke()
    k = koraci(slika, postavke)
    return osobine_iz_kandidata(k["kandidati"], int((k["boja"] > 0).sum()), int((k["tijelo"] > 0).sum()))


def osobine_iz_kandidata(lista: list[dict], boja_px: int, tijelo_px: int) -> dict:
    """Brojevi za fuziju iz već nađenih kandidata (isti ključevi kao ``osobine_slike``).

    Ulaz:
        lista: kandidati koji su prošli filter oblika.
        boja_px: pikseli maske boje (prije filtera oblika); tijelo_px: pikseli maske tijela.
    """
    naj = najbolji(lista)
    return {
        "broj_kandidata": len(lista),
        "povrsina_najboljeg": naj["povrsina"] if naj else 0,
        "okruglost_najboljeg": round(naj["okruglost"], 4) if naj else 0.0,
        "udio_boje_varoe": round(boja_px / tijelo_px, 6) if tijelo_px else 0.0,
    }

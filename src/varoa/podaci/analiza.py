"""Analiza slika po klasama: rezolucija, svjetlina, kontrast i boja.

Pitanje: razlikuju li se klase ``varoa`` i ``bez_varoe`` po nečemu osim varoe?
Ako se razlikuju (npr. po veličini slike, svjetlini ili boji pozadine), mreža može
naučiti tu razliku umjesto same varoe.

Boja pozadine se mjeri na dva načina:

- ``pozadina_r/g/b``: istom funkcijom kao u normalizaciji klasične grane
  (``varoa.klasicno.predobrada.boja_pozadine``, medijan piksela sa sva četiri ruba);
- ``pozadina_bocno_r/g/b``: samo lijevi i desni rub. Pčela je uspravna i može dodirivati
  gornji ili donji rub, a bočni rubovi su skoro uvijek čista pozadina.

Sve funkcije vraćaju samo **brojeve**, nikad slike, pa se rezultati smiju
snimiti u ``results/*.csv``.

Primjer::

    from varoa.konfiguracija import ucitaj_konfiguraciju
    from varoa.podaci.analiza import analiziraj_skup, sazetak_po_klasi

    cfg = ucitaj_konfiguraciju()
    tabela, histogrami = analiziraj_skup(cfg["putanje"]["izvor"])
    sazetak_po_klasi(tabela)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image

from varoa.klasicno.predobrada import boja_pozadine
from varoa.podaci.dataset import KLASE
from varoa.podaci.priprema import FAJL_OZNAKA, FOLDER_SLIKA, klasa_slike

# Pillow čuva nijansu H kao cijeli broj 0–254: 255 nivoa po ~1,41° (255 bi bilo 360° = 0°).
# Broj binova mora dijeliti 255, da svaki bin dobije isti broj nivoa: 51 binova = 5 nivoa = ~7,06°.
NIVOA_H = 255
BINOVA_H = 51
PRAG_ZASICENJA = 0.15    # nijansa se računa samo za piksele sa S i V iznad praga (0–1)
SIRINA_RUBA = 5          # px sa svake strane slike koji se uzimaju kao pozadina (kao u configs/klasicno.yaml)

# Mjere po slici koje se porede između klasa (kolone u tabeli iz statistike_slike).
# Nijansa (H) je ugao, pa se ne poredi preko srednje vrijednosti, nego preko histograma.
MJERE = ("sirina", "visina", "omjer", "svjetlina", "kontrast", "s_srednja", "v_srednja", "udio_obojenih",
         "pozadina_r", "pozadina_g", "pozadina_b", "pozadina_bocno_r", "pozadina_bocno_g", "pozadina_bocno_b")

# Ostale oznake iz data.json koje se prepisuju u tabelu (ne mijenjaju klasu, služe za provjere,
# npr. da li je razlika u boji posljedica polena).
DODATNE_OZNAKE = {"polen": "pollen", "hladi": "cooling"}


def statistike_slike(slika: Image.Image | np.ndarray | Path | str,
                     binova_h: int = BINOVA_H,
                     prag: float = PRAG_ZASICENJA,
                     sirina_ruba: int = SIRINA_RUBA) -> tuple[dict, np.ndarray]:
    """Izračunaj brojeve za jednu sliku.

    Ulaz:
        slika: putanja, PIL slika (bilo koji mod, pretvara se u RGB) ili numpy niz
            RGB, tip uint8, oblik (visina, širina, 3) – isti oblik kao u klasičnoj grani.
        binova_h: broj binova histograma nijanse (H). Mora dijeliti 255
            (npr. 15, 17, 51, 85), da svaki bin pokrije isti broj nivoa nijanse.
        prag: minimalno zasićenje S i vrijednost V (0–1) da bi se piksel brojao
            u histogram nijanse. Kod sivih i tamnih piksela nijansa je šum.
        sirina_ruba: koliko px sa svake strane se uzima kao pozadina.

    Izlaz:
        ``(mjere, histogram_h)``

        - ``mjere``: rječnik sa ključevima iz ``MJERE`` i ``h_srednja``.
          ``udio_obojenih`` je udio piksela koji su ušli u histogram nijanse.
          Svjetlina i kontrast su srednja vrijednost i std sive slike (0–255).
          ``pozadina_r/g/b`` je medijan boje sva četiri ruba slike (0–255),
          ``pozadina_bocno_r/g/b`` medijan samo lijevog i desnog ruba.
          ``h_srednja`` je kružna srednja vrijednost nijanse u stepenima (0–360),
          ``NaN`` ako nema obojenih piksela; ``s_srednja`` i ``v_srednja`` su 0–255.
        - ``histogram_h``: normalizovan histogram nijanse (zbir 1, ili sve nule
          ako nema obojenih piksela), dužine ``binova_h``.
    """
    if NIVOA_H % binova_h:
        raise ValueError(f"binova_h mora dijeliti {NIVOA_H} (npr. 15, 17, 51, 85), a zadato je {binova_h}.")

    if isinstance(slika, np.ndarray):
        slika = Image.fromarray(slika.astype(np.uint8), "RGB")
    elif not isinstance(slika, Image.Image):
        with Image.open(slika) as s:
            slika = s.convert("RGB")
    else:
        slika = slika.convert("RGB")

    sirina, visina = slika.size
    siva = np.asarray(slika.convert("L"), dtype=np.float64)
    hsv = np.asarray(slika.convert("HSV"), dtype=np.float64)    # PIL: H, S, V u 0–255
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    maska = (s >= prag * 255) & (v >= prag * 255)
    nivoi = h[maska].astype(int)                                   # PIL H: cijeli broj 0–254
    if nivoi.size:
        ugao = (nivoi + 0.5) / NIVOA_H * 2 * np.pi                 # sredina nivoa → radijani
        h_srednja = float(np.degrees(np.arctan2(np.sin(ugao).mean(), np.cos(ugao).mean())) % 360)
        histogram = histogram_nijanse(nivoi, binova_h)
        histogram = histogram / histogram.sum()
    else:
        h_srednja = float("nan")
        histogram = np.zeros(binova_h)

    niz = np.asarray(slika)
    pozadina = boja_pozadine(niz, sirina_ruba)
    pozadina_bocno = boja_pozadine_bocno(niz, sirina_ruba)

    mjere = {
        "sirina": sirina,
        "visina": visina,
        "omjer": sirina / visina,
        "svjetlina": float(siva.mean()),
        "kontrast": float(siva.std()),
        "h_srednja": h_srednja,
        "s_srednja": float(s.mean()),
        "v_srednja": float(v.mean()),
        "udio_obojenih": float(maska.mean()),
        "pozadina_r": float(pozadina[0]),
        "pozadina_g": float(pozadina[1]),
        "pozadina_b": float(pozadina[2]),
        "pozadina_bocno_r": float(pozadina_bocno[0]),
        "pozadina_bocno_g": float(pozadina_bocno[1]),
        "pozadina_bocno_b": float(pozadina_bocno[2]),
    }
    return mjere, histogram


def boja_pozadine_bocno(slika: np.ndarray, sirina_ruba: int = SIRINA_RUBA) -> np.ndarray:
    """Boja pozadine kao medijan piksela samo sa lijevog i desnog ruba slike.

    Za razliku od ``boja_pozadine`` (sva četiri ruba), ne uzima gornji i donji rub,
    koje uspravna pčela može dodirivati glavom ili zatkom.

    Ulaz:
        slika: RGB, uint8, oblik (visina, širina, 3).
        sirina_ruba: koliko px sa svake strane se uzima.
    Izlaz:
        niz od 3 broja: R, G, B pozadine.
    """
    r = sirina_ruba
    okvir = np.concatenate([slika[:, :r].reshape(-1, 3), slika[:, -r:].reshape(-1, 3)])
    return np.median(okvir, axis=0)


def histogram_nijanse(nivoi: np.ndarray, binova_h: int = BINOVA_H) -> np.ndarray:
    """Prebroj nivoe nijanse (cijeli brojevi 0–254, kako ih daje Pillow) po binovima.

    Računa se na cijelim brojevima, bez pretvaranja u uglove, pa nema zaokruživanja na
    granicama binova: nivo ``k`` ide u bin ``k // (255 // binova_h)``. Sa 51 binom
    nivoi 0–4 idu u bin 0, 5–9 u bin 1, ... 250–254 u bin 50.

    Ulaz:
        nivoi: niz cijelih brojeva 0–254.
        binova_h: broj binova, mora dijeliti 255.
    Izlaz:
        niz dužine ``binova_h`` sa brojem nivoa u svakom binu (nije normalizovan).
    """
    if NIVOA_H % binova_h:
        raise ValueError(f"binova_h mora dijeliti {NIVOA_H} (npr. 15, 17, 51, 85), a zadato je {binova_h}.")
    nivoi = np.asarray(nivoi, dtype=int) % NIVOA_H                # 255 bi bilo 360° = 0° (crvena)
    return np.bincount(nivoi // (NIVOA_H // binova_h), minlength=binova_h)


def analiziraj_skup(izvor: Path, binova_h: int = BINOVA_H, prag: float = PRAG_ZASICENJA,
                    sirina_ruba: int = SIRINA_RUBA,
                    obrada: Callable[[np.ndarray], np.ndarray] | None = None,
                    napredak: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """Izračunaj ``statistike_slike`` za sve slike iz BeeAlarmed dataseta.

    Klasa se određuje istim pravilom kao u pripremi (``klasa_slike``): ose se
    izbacuju, slike koje nedostaju u ``images_300/`` se preskaču.

    Ulaz:
        izvor: folder sa ``images_300/`` i ``data.json`` (``putanje.izvor``).
        binova_h, prag, sirina_ruba: kao u ``statistike_slike``.
        obrada: funkcija koja se primijeni na svaku sliku (numpy RGB uint8) prije
            mjerenja, npr. normalizacija iz klasične grane. ``None`` = original.

    Izlaz:
        ``(tabela, histogrami)``

        - ``tabela``: jedan red po slici, kolone ``ime``, ``klasa``, ``polen``, ``hladi``
          (oznake iz ``data.json``) i sve mjere.
          Sadrži imena slika, pa se snima samo lokalno (``putanje.rezultati``).
        - ``histogrami``: niz oblika ``(broj slika, binova_h)``, isti redoslijed kao tabela.
    """
    izvor = Path(izvor)
    with open(izvor / FAJL_OZNAKA, encoding="utf-8") as f:
        oznake = json.load(f)

    slike = []
    for ime in sorted(oznake):
        klasa = klasa_slike(oznake[ime])
        putanja = izvor / FOLDER_SLIKA / ime
        if klasa is not None and putanja.is_file():
            dodatno = {kolona: bool(oznake[ime].get(kljuc)) for kolona, kljuc in DODATNE_OZNAKE.items()}
            slike.append((ime, klasa, dodatno, putanja))

    if napredak:
        from tqdm.auto import tqdm
        slike = tqdm(slike, desc="Analiza slika")

    redovi, histogrami = [], []
    for ime, klasa, dodatno, putanja in slike:
        with Image.open(putanja) as s:
            slika = np.asarray(s.convert("RGB"))
        if obrada is not None:
            slika = obrada(slika)
        mjere, histogram = statistike_slike(slika, binova_h=binova_h, prag=prag, sirina_ruba=sirina_ruba)
        redovi.append({"ime": ime, "klasa": klasa, **dodatno, **mjere})
        histogrami.append(histogram)

    return pd.DataFrame(redovi), np.array(histogrami).reshape(len(redovi), binova_h)


def rezolucije(tabela: pd.DataFrame, najcescih: int = 5) -> pd.DataFrame:
    """Najčešće rezolucije (širina × visina) po klasi i ukupno.

    Izlaz: kolone ``rezolucija``, ``bez_varoe``, ``varoa``, ``ukupno``,
    sortirano po ``ukupno``, samo ``najcescih`` redova.
    """
    r = tabela.assign(rezolucija=tabela["sirina"].astype(str) + "×" + tabela["visina"].astype(str))
    broj = pd.crosstab(r["rezolucija"], r["klasa"]).reindex(columns=list(KLASE), fill_value=0)
    broj["ukupno"] = broj.sum(axis=1)
    return broj.sort_values("ukupno", ascending=False).head(najcescih).reset_index()


def cohenov_d(a: np.ndarray, b: np.ndarray) -> float:
    """Standardizovana razlika srednjih vrijednosti (Cohenov d) između ``a`` i ``b``.

    ``d = (mean(a) - mean(b)) / zajednička std``. Orijentaciono:
    |d| < 0.2 zanemarljivo, ~0.5 srednje, > 0.8 veliko.
    Vraća 0 ako obje grupe nemaju rasipanja.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    na, nb = len(a), len(b)
    zajednicka = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return 0.0 if zajednicka == 0 else float((a.mean() - b.mean()) / zajednicka)


def sazetak_po_klasi(tabela: pd.DataFrame, mjere=MJERE) -> pd.DataFrame:
    """Sažetak svake mjere po klasi + Cohenov d (``varoa`` u odnosu na ``bez_varoe``).

    Izlaz: jedan red po mjeri, kolone
    ``mjera, {klasa}_srednja, {klasa}_std, {klasa}_min, {klasa}_max`` za obje klase i ``cohenov_d``.
    Samo brojevi, bez imena slika – ovo ide u ``results/analiza_slika.csv``.
    """
    redovi = []
    for mjera in mjere:
        red = {"mjera": mjera}
        for klasa in KLASE:
            x = tabela.loc[tabela["klasa"] == klasa, mjera]
            red |= {f"{klasa}_srednja": x.mean(), f"{klasa}_std": x.std(),
                    f"{klasa}_min": x.min(), f"{klasa}_max": x.max()}
        red["cohenov_d"] = cohenov_d(tabela.loc[tabela["klasa"] == "varoa", mjera],
                                     tabela.loc[tabela["klasa"] == "bez_varoe", mjera])
        redovi.append(red)
    return pd.DataFrame(redovi)


def histogram_po_klasi(tabela: pd.DataFrame, histogrami: np.ndarray) -> dict[str, np.ndarray]:
    """Prosječan histogram nijanse po klasi (svaka slika ima istu težinu)."""
    return {k: histogrami[(tabela["klasa"] == k).to_numpy()].mean(axis=0) for k in KLASE}


def bhattacharyya(p: np.ndarray, q: np.ndarray) -> float:
    """Bhattacharyyin koeficijent dva normalizovana histograma: 1 = isti, 0 = bez preklapanja."""
    return float(np.sum(np.sqrt(np.asarray(p) * np.asarray(q))))

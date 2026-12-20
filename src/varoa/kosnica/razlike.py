"""Mjere pčele za poređenje naših slika iz košnice i BeeAlarmed slika (#99).

Tijelo pčele se opisuje **elipsom** (centar, dužina, širina, ugao):

- na našim slikama iz 4 klika (vrh glave, vrh zatka, dvije tačke na najširem dijelu; ``elipsa_iz_klikova``);
- na BeeAlarmed slikama iz maske tijela (``klasicno.tijelo``; ``elipsa_iz_maske``).

Za svaku pčelu (``mjere_pcele``):

1. veličina: dužina i širina tijela (px), udio slike koji tijelo zauzima;
2. orijentacija: ugao ose tijela prema vertikali (0° = uspravno, 0–180°);
3. pozadina: srednja boja (R, G, B) i raspon (standardna devijacija svjetline) u prstenu oko tijela;
4. svjetlo: svjetlina (V) i balans boje (R/G, B/G) pozadine i tijela;
5. boja tijela: medijan H, S, V unutar elipse smanjene na 70 % (bez ruba, nogu i pozadine);
6. oštrina: varijansa Laplasijana unutar iste elipse, poslije skaliranja na dužinu tijela
   ``DUZINA_ZA_OSTRINU`` (oštrina zavisi od veličine, pa se poredi na istoj skali).

Balans boje (``gray_world``, ``bijela_tacka``) i razlika boje tijela dvije grupe (``razlika_boje``)
služe za izbor metode balansa za prevođenje izreza u BeeAlarmed format (#101).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

UNUTRASNJI = 0.7                     # elipsa tijela smanjena na 70 % za boju i oštrinu
PRSTEN = (1.3, 1.8)                  # pozadina: između 1,3× i 1,8× elipse tijela
DUZINA_ZA_OSTRINU = 200              # px: obje grupe se za oštrinu skaliraju na istu dužinu tijela
NIVOA_HISTOGRAMA = 16


# ---------- elipsa tijela ----------

def elipsa_iz_klikova(glava, rep, bok1, bok2) -> dict:
    """Elipsa tijela iz 4 klika (x, y): vrh glave, vrh zatka i dvije tačke na najširem dijelu.

    Izlaz:
        {"cx", "cy", "duzina", "sirina", "ugao"}; ugao ose glava–zadak prema vertikali u stepenima
        (0–180), "smjer" = ugao od glave prema zatku (0–360, 0 = glava gore).
    """
    g, r, b1, b2 = (np.asarray(t, float) for t in (glava, rep, bok1, bok2))
    osa = r - g
    duzina = float(np.hypot(*osa))
    if duzina == 0:
        raise ValueError("Glava i zadak su na istoj tački.")
    jedinicna = osa / duzina
    normala = np.array([-jedinicna[1], jedinicna[0]])
    sirina = float(abs(np.dot(b2 - b1, normala)))
    # isti ugao kao u cv2.ellipse/fitEllipse: duža osa ide u smjeru (-sin a, cos a); 0 = glava gore
    smjer = math.degrees(math.atan2(-osa[0], osa[1])) % 360
    centar = (g + r) / 2
    return {"cx": float(centar[0]), "cy": float(centar[1]), "duzina": duzina, "sirina": sirina,
            "ugao": smjer % 180, "smjer": smjer}


def elipsa_iz_maske(maska: np.ndarray) -> dict | None:
    """Elipsa najveće mrlje maske tijela (``cv2.fitEllipse``); None ako mrlje nema.

    Ugao je osa tijela prema vertikali (0–180°); smjer glava–zadak se iz maske ne zna.
    """
    m = (np.asarray(maska) > 0).astype(np.uint8)
    konture, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not konture:
        return None
    k = max(konture, key=cv2.contourArea)
    if len(k) < 5:
        return None
    (cx, cy), (a, b), ugao = cv2.fitEllipse(k)
    # fitEllipse: ugao je ugao ose "a" (širina) prema horizontali → osa dužine prema vertikali
    if a > b:
        a, b, ugao = b, a, ugao + 90
    return {"cx": float(cx), "cy": float(cy), "duzina": float(b), "sirina": float(a), "ugao": float(ugao % 180)}


def maska_elipse(oblik, elipsa: dict, faktor: float = 1.0) -> np.ndarray:
    """Bool maska elipse tijela (oblik slike (visina, širina)), uvećane/smanjene za ``faktor``."""
    m = np.zeros(oblik[:2], np.uint8)
    ose = (max(1, int(round(elipsa["sirina"] * faktor / 2))), max(1, int(round(elipsa["duzina"] * faktor / 2))))
    cv2.ellipse(m, (int(round(elipsa["cx"])), int(round(elipsa["cy"]))), ose, elipsa["ugao"], 0, 360, 1, -1)
    return m.astype(bool)


# ---------- mjere ----------

def ostrina(slika_rgb: np.ndarray, maska: np.ndarray) -> float:
    """Varijansa Laplasijana sive slike unutar maske."""
    siva = cv2.cvtColor(slika_rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(siva, cv2.CV_64F)
    return float(lap[maska].var()) if maska.any() else float("nan")


def _balans(rgb_pikseli: np.ndarray) -> tuple[float, float]:
    r, g, b = (float(np.mean(rgb_pikseli[:, i])) for i in range(3))
    return (r / g if g else float("nan"), b / g if g else float("nan"))


def mjere_pcele(slika_rgb: np.ndarray, elipsa: dict, povrsina_slike: float | None = None) -> dict:
    """Sve mjere jedne pčele (vidi opis modula).

    Ulaz:
        slika_rgb: slika na kojoj je elipsa (cijela BeeAlarmed slika ili izrez iz košnice).
        povrsina_slike: površina "slike" za udio (BeeAlarmed: 150 × 300; košnica: cijela slika); None =
            površina ``slika_rgb``.
    """
    oblik = slika_rgb.shape
    tijelo = maska_elipse(oblik, elipsa, UNUTRASNJI)
    pozadina = maska_elipse(oblik, elipsa, PRSTEN[1]) & ~maska_elipse(oblik, elipsa, PRSTEN[0])
    hsv = cv2.cvtColor(slika_rgb, cv2.COLOR_RGB2HSV)
    povrsina_slike = povrsina_slike or oblik[0] * oblik[1]
    r = {
        "duzina_px": elipsa["duzina"], "sirina_px": elipsa["sirina"],
        "odnos_osa": elipsa["duzina"] / elipsa["sirina"] if elipsa["sirina"] else float("nan"),
        "udio_slike": math.pi * elipsa["duzina"] * elipsa["sirina"] / 4 / povrsina_slike,
        "ugao": elipsa["ugao"],
    }
    if pozadina.any():
        p = slika_rgb[pozadina].astype(float)
        r |= {"pozadina_r": p[:, 0].mean(), "pozadina_g": p[:, 1].mean(), "pozadina_b": p[:, 2].mean(),
              "pozadina_v": float(np.median(hsv[..., 2][pozadina])),
              "pozadina_raspon": float(cv2.cvtColor(slika_rgb, cv2.COLOR_RGB2GRAY)[pozadina].std())}
        r["pozadina_rg"], r["pozadina_bg"] = _balans(p)
    if tijelo.any():
        t = hsv[tijelo]
        r |= {"tijelo_h": float(np.median(t[:, 0])), "tijelo_s": float(np.median(t[:, 1])),
              "tijelo_v": float(np.median(t[:, 2]))}
        r["tijelo_rg"], r["tijelo_bg"] = _balans(slika_rgb[tijelo].astype(float))
    faktor = DUZINA_ZA_OSTRINU / elipsa["duzina"]
    manja = cv2.resize(slika_rgb, None, fx=faktor, fy=faktor,
                       interpolation=cv2.INTER_AREA if faktor < 1 else cv2.INTER_CUBIC)
    skalirana = {k: (v * faktor if k in ("cx", "cy", "duzina", "sirina") else v) for k, v in elipsa.items()}
    r["ostrina"] = ostrina(manja, maska_elipse(manja.shape, skalirana, UNUTRASNJI))
    return r


# ---------- izrez oko pčele ----------

def izrez(slika: np.ndarray, elipsa: dict, rub: float = 1.0) -> tuple[np.ndarray, dict]:
    """Kvadratni izrez oko pčele (stranica = (1 + 2·rub) × dužina tijela), i elipsa u koordinatama izreza."""
    pola = int(round(elipsa["duzina"] * (0.5 + rub)))
    x0, y0 = int(round(elipsa["cx"])) - pola, int(round(elipsa["cy"])) - pola
    v, s = slika.shape[:2]
    rez = slika[max(y0, 0):min(y0 + 2 * pola, v), max(x0, 0):min(x0 + 2 * pola, s)]
    return rez, dict(elipsa, cx=elipsa["cx"] - max(x0, 0), cy=elipsa["cy"] - max(y0, 0))


# ---------- balans boje ----------

def gray_world(slika_rgb: np.ndarray) -> np.ndarray:
    """Sivi svijet: svaki kanal se skalira tako da prosjek slike bude siv (R = G = B)."""
    s = slika_rgb.astype(np.float64)
    prosjek = s.reshape(-1, 3).mean(axis=0)
    return np.clip(s * (prosjek.mean() / np.maximum(prosjek, 1e-6)), 0, 255).astype(np.uint8)


def bijela_tacka(slika_rgb: np.ndarray, procenat: float = 1.0) -> np.ndarray:
    """Bijela tačka: najsvjetlijih ``procenat`` % piksela postaje bijelo (svaki kanal posebno)."""
    s = slika_rgb.astype(np.float64)
    vrh = np.percentile(s.reshape(-1, 3), 100 - procenat, axis=0)
    return np.clip(s * (255.0 / np.maximum(vrh, 1e-6)), 0, 255).astype(np.uint8)


BALANSI = {"bez": lambda s: s, "gray_world": gray_world, "bijela_tacka": bijela_tacka}


def histogram_boje(pikseli_rgb: np.ndarray, nivoa: int = NIVOA_HISTOGRAMA) -> np.ndarray:
    """Normalizovan 3D HSV histogram (nivoa³ polja) piksela (n, 3) RGB."""
    hsv = cv2.cvtColor(np.asarray(pikseli_rgb, np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    h = np.minimum(hsv[:, 0].astype(int) * nivoa // 180, nivoa - 1)
    s = hsv[:, 1].astype(int) * nivoa // 256
    v = hsv[:, 2].astype(int) * nivoa // 256
    hist = np.bincount((h * nivoa + s) * nivoa + v, minlength=nivoa ** 3).astype(np.float32)
    return hist / max(hist.sum(), 1)


def razlika_boje(pikseli_a: np.ndarray, pikseli_b: np.ndarray) -> float:
    """Bhattacharyya udaljenost 3D HSV histograma dvije grupe piksela (0 = iste raspodjele, 1 = bez preklapanja)."""
    return float(cv2.compareHist(histogram_boje(pikseli_a), histogram_boje(pikseli_b), cv2.HISTCMP_BHATTACHARYYA))

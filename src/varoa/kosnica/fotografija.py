"""Fotografija jedne pčele na jednoličnoj pozadini → Izrez (#103), da ide kroz prevođenje (#101).

Izdvajanje (#100) radi za slike košnice (drvo, pčela ~500 px). Ovdje je pčela najveći objekat na slici, a
pozadina je boja rubova slike; dužina i ugao se mjere iz maske, bez pretpostavke o veličini.
"""

import cv2
import numpy as np

from varoa.kosnica.izdvajanje import Izrez, disk, osobine_mrlje, popuni_rupe


def izrez_iz_fotografije(slika: np.ndarray, udio_ruba: float = 0.05) -> Izrez:
    """Slika (RGB uint8) sa jednom pčelom → Izrez cijele slike sa maskom pčele."""
    h, w = slika.shape[:2]
    r = max(2, round(udio_ruba * min(h, w)))
    lab = cv2.cvtColor(cv2.GaussianBlur(slika, (0, 0), 1.0), cv2.COLOR_RGB2LAB).astype(np.float32)
    rub = np.concatenate([lab[:r].reshape(-1, 3), lab[-r:].reshape(-1, 3),
                          lab[:, :r].reshape(-1, 3), lab[:, -r:].reshape(-1, 3)])
    pozadina = np.median(rub, axis=0)                      # medijan: rub smije malo zahvatiti i pčelu

    razlika = np.linalg.norm(lab - pozadina, axis=2)       # udaljenost boje od pozadine (LAB)
    r8 = np.clip(razlika * 255 / max(razlika.max(), 1), 0, 255).astype(np.uint8)
    _, m = cv2.threshold(r8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = disk(max(1, round(0.01 * min(h, w))))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)

    n, oznake, stat, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        raise ValueError("Na slici nije nađena pčela.")
    najveca = oznake == 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))
    maska = popuni_rupe(najveca)

    o = osobine_mrlje(maska)
    return Izrez(slika=slika, maska=maska, okvir=(0, 0, w, h), ugao=(o["ugao"] - 90) % 180,
                 duzina=o["duzina"], sirina=o["sirina"], solidnost=o["solidnost"],
                 pov_rel=1.0, ostrina=0.0, uz_strukturu=0.0)

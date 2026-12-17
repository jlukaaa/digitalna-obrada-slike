"""Testovi evaluacije klasične grane (pravilo odluke, metrike, izbor postavke, tabela po slici)."""

import csv

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from varoa.klasicno.evaluacija import (
    izaberi_postavku, metrike_klasicne, mrlje_slike, osobine_dijela, osobine_za_filter, slike_dijela,
)
from varoa.klasicno.oblik import KLJUCEVI, osobine_slike
from varoa.klasicno.predobrada import ucitaj_postavke


def _pcela(sa_grinjom: bool):
    """Umjetna pčela kao u test_oblik: pozadina referentne boje, smeđe tijelo, opciono grinja."""
    postavke = ucitaj_postavke()
    pozadina = tuple(int(x) for x in postavke["normalizacija"]["referenca_pozadine"])
    slika = np.full((300, 150, 3), pozadina, dtype=np.uint8)
    cv2.ellipse(slika, (75, 150), (40, 110), 0, 0, 360, (150, 110, 50), -1)
    if sa_grinjom:
        varoa = cv2.cvtColor(np.uint8([[[155, 90, 130]]]), cv2.COLOR_HSV2RGB)[0, 0]
        cv2.ellipse(slika, (75, 130), (12, 11), 0, 0, 360, tuple(int(x) for x in varoa), -1)
    return slika, postavke


def test_metrike_pravila_bar_jedan_kandidat():
    oznake = [1, 1, 1, 0, 0, 0, 0]
    broj = [2, 1, 0, 0, 1, 0, 0]          # tp 2, fn 1, fp 1, tn 3
    m = metrike_klasicne(oznake, broj, min_kandidata=1)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 3)
    assert m["preciznost"] == pytest.approx(2 / 3) and m["odziv"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3) and m["min_kandidata"] == 1
    m2 = metrike_klasicne(oznake, broj, min_kandidata=2)
    assert (m2["tp"], m2["fp"]) == (1, 0) and m2["preciznost"] == 1.0


def test_izbor_postavke_preciznost_pa_odziv():
    t = pd.DataFrame([
        {"postavka": "a", "preciznost": 0.97, "odziv": 0.40, "f05": 0.76},
        {"postavka": "b", "preciznost": 0.96, "odziv": 0.55, "f05": 0.85},
        {"postavka": "c", "preciznost": 0.80, "odziv": 0.90, "f05": 0.82},
    ])
    red, ok = izaberi_postavku(t)
    assert ok and red["postavka"] == "b"


def test_izbor_postavke_kad_95_nije_dostignuto():
    t = pd.DataFrame([
        {"postavka": "a", "preciznost": 0.50, "odziv": 0.90, "f05": 0.55},
        {"postavka": "b", "preciznost": 0.70, "odziv": 0.60, "f05": 0.68},
    ])
    red, ok = izaberi_postavku(t)
    assert not ok and red["postavka"] == "b"
    with pytest.raises(ValueError):
        izaberi_postavku(t.iloc[:0])


def test_mrlje_slike_isto_kao_osobine_slike():
    for sa_grinjom in (True, False):
        slika, postavke = _pcela(sa_grinjom)
        lista, boja_px, tijelo_px = mrlje_slike(slika, postavke)
        assert osobine_za_filter(lista, boja_px, tijelo_px, postavke["oblik"]) == osobine_slike(slika, postavke)


def test_osobine_dijela(tmp_path):
    with open(tmp_path / "podjela.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["ime", "klasa", "dio"])
        w.writeheader()
        w.writerows([{"ime": "a.png", "klasa": "varoa", "dio": "val"},
                     {"ime": "b.png", "klasa": "bez_varoe", "dio": "val"},
                     {"ime": "c.png", "klasa": "varoa", "dio": "train"}])
    for ime, klasa, grinja in (("a.png", "varoa", True), ("b.png", "bez_varoe", False)):
        (tmp_path / "val" / klasa).mkdir(parents=True, exist_ok=True)
        Image.fromarray(_pcela(grinja)[0]).save(tmp_path / "val" / klasa / ime)
    assert slike_dijela(tmp_path, "val") == [("a.png", "varoa"), ("b.png", "bez_varoe")]
    t = osobine_dijela(tmp_path, "val", napredak=False)
    assert list(t.columns) == ["ime", "oznaka", *KLJUCEVI]
    assert t["oznaka"].tolist() == [1, 0]
    assert t["broj_kandidata"].tolist() == [1, 0]
    m = metrike_klasicne(t["oznaka"], t["broj_kandidata"])
    assert m["preciznost"] == 1.0 and m["odziv"] == 1.0

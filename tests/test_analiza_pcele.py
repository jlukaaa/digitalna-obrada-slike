"""Analiza jedne pčele za interfejs (#102) – netrenirani CNN i mali model klasične grane."""

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from varoa.fuzija import NEMA, PRAG_KLASICNO, PROVJERI, VAROA, odluka
from varoa.klasicno.histogram_boje import napravi_model as model_boje
from varoa.klasicno.histogram_boje import u_prostor
from varoa.klasicno.predobrada import normalizuj, ucitaj_postavke
from varoa.klasicno.skor_mrlje import OSOBINE
from varoa.klasicno.tijelo import maska_tijela
from varoa.model.arhitektura import napravi_model
from varoa.model.checkpoint import sacuvaj
from varoa.predikcija import FAJL_FUZIJE, Modeli, analiziraj_pcelu, ucitaj_modele

META = {"ime": "resnet18", "klase": ["bez_varoe", "varoa"], "velicina_slike": 224}
FUZIJA = {"prag_klasicno": 0.93, "prag_sigurnog_cnn": None}


def u_rgb(h, s, v):
    return tuple(int(k) for k in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2RGB)[0, 0])


def pcela(ose=(40, 110), grinja=True):
    """Kao BeeAlarmed, 150 × 300: zelena pozadina, narandžasto tijelo, ljubičasta "grinja" u sredini."""
    slika = np.full((300, 150, 3), (136, 220, 184), np.uint8)
    cv2.ellipse(slika, (75, 150), ose, 0, 0, 360, u_rgb(20, 120, 150), -1)
    if grinja:
        cv2.circle(slika, (75, 150), 12, u_rgb(170, 130, 150), -1)
    return slika


@pytest.fixture(scope="module")
def postavke():
    return ucitaj_postavke()


@pytest.fixture(scope="module")
def klasicno(postavke):
    """Mali model klasične grane: boja "grinje" naspram tijela sa jedne umjetne slike, skor iz omjera boje."""
    n = postavke["normalizacija"]
    norm = normalizuj(pcela(), n)
    tijelo = maska_tijela(norm, n["referenca_pozadine"], **postavke["maska_tijela"]) > 0
    krug = np.zeros(tijelo.shape, np.uint8)
    cv2.circle(krug, (75, 150), 12, 1, -1)
    lab = u_prostor(norm, "lab")
    tezine = [0.0] * len(OSOBINE)
    tezine[OSOBINE.index("omjer_srednji")] = 3.0
    return {
        "boja": model_boje(lab[(krug > 0) & tijelo], lab[(krug == 0) & tijelo], "lab", nivoa=16),
        "maska": {"prag_omjera": 0.5, "otvaranje": 3, "zatvaranje": 3},
        "skor": {"osobine": list(OSOBINE), "srednja": [0.0] * len(OSOBINE), "std": [1.0] * len(OSOBINE),
                 "tezine": tezine, "presjek": -1.0},
        "prag_slike": 0.5,
    }


def modeli(klasicno, postavke, prag_cnn):
    """Netrenirani CNN; prag 0 → CNN uvijek kaže varoa, prag iznad 1 → nikad."""
    cnn = napravi_model(pretreniran=False).eval()
    return Modeli(cnn, {**META, "prag": prag_cnn}, klasicno, postavke, FUZIJA)


def test_fuzija_yaml_isti_prag_kao_fuzija():
    with open(FAJL_FUZIJE, encoding="utf-8") as f:
        p = yaml.safe_load(f)
    assert p["prag_klasicno"] == PRAG_KLASICNO
    assert p["prag_sigurnog_cnn"] is None          # isključeno do #105


@pytest.mark.parametrize("prag_cnn, grinja, ocekivano", [
    (0.0, True, VAROA),          # obje grane kažu da
    (0.0, False, PROVJERI),      # CNN da, klasika ne
    (1.01, True, PROVJERI),      # CNN ne, klasika da
    (1.01, False, NEMA),         # obje kažu ne
])
def test_odluka(klasicno, postavke, prag_cnn, grinja, ocekivano):
    a = analiziraj_pcelu(pcela(grinja=grinja), modeli(klasicno, postavke, prag_cnn))
    assert a.odluka == ocekivano
    tabela = pd.DataFrame({"p_cnn": [a.p_cnn], "skor_klasicno": [a.skor_klasicno]})
    assert a.odluka == odluka(tabela, prag_cnn, FUZIJA["prag_klasicno"]).iloc[0]   # isto pravilo kao fuzija.py
    assert 0.0 <= a.p_cnn <= 1.0


def test_kandidati_i_udio_tijela(klasicno, postavke):
    a = analiziraj_pcelu(pcela(), modeli(klasicno, postavke, 0.5))
    assert a.skor_klasicno > 0.9
    assert len(a.kandidati) == 1
    x, y, w, h = a.kandidati[0]["okvir"]
    assert x <= 75 <= x + w and y <= 150 <= y + h          # okvir je oko "grinje"
    assert a.pogodna and 0.2 <= a.udio_tijela < 0.5


def test_mala_pcela_nije_pogodna(klasicno, postavke):
    a = analiziraj_pcelu(pcela(ose=(15, 40), grinja=False), modeli(klasicno, postavke, 0.5))
    assert not a.pogodna and a.udio_tijela < 0.2
    assert a.kandidati == []


def test_model_bez_praga(tmp_path):
    with open(FAJL_FUZIJE, encoding="utf-8") as f:
        ime = yaml.safe_load(f)["model_cnn"]
    sacuvaj(napravi_model(pretreniran=False), tmp_path / ime, META)          # nije evaluiran: nema "prag"
    with pytest.raises(ValueError, match="nema prag"):
        ucitaj_modele({"modeli": tmp_path}, uredjaj="cpu")

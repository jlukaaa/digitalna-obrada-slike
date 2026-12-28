"""Sažetak provjere na slikama iz košnice (#105) – umjetne tabele, bez slika."""

import pandas as pd
import pytest

from varoa.kosnica.provjera import ocisti_ocjene, sazetak_ocjena, sazetak_odluka


def slike_i_pcele():
    slike = pd.DataFrame({
        "original": ["a", "b", "c", "k"],
        "kosnica": ["K1", "K1", "K6", "K1"],
        "folder": ["Slike6", "Slike7", "Slike6", "FajloviSaZelenimZutim"],
        "spojene": [1, 0, 0, 5], "rub": [3, 2, 1, 5], "premala": [0, 1, 0, 5], "izduzena": [0, 0, 1, 5],
        "mutna": [1, 0, 0, 5],
    })
    pcele = pd.DataFrame({
        "kosnica": ["K1", "K1", "K1", "K6", "K1"],
        "folder": ["Slike6", "Slike6", "Slike7", "Slike6", "FajloviSaZelenimZutim"],
        "odluka": ["nema varoe", "varoa", "provjeri ručno", "nema varoe", "varoa"],
    })
    return slike, pcele


def test_sazetak_odluka_po_kosnici_bez_kopija():
    t = sazetak_odluka(*slike_i_pcele()).set_index("kosnica")
    kolone = ["slike", "pcele", "nema varoe", "provjeri ručno", "varoa", "rub"]
    assert t.loc["K1", kolone].tolist() == [2, 3, 1, 1, 1, 5]
    assert t.loc["K6", ["slike", "pcele", "varoa", "izduzena"]].tolist() == [1, 1, 0, 1]
    assert t.loc["ukupno", ["slike", "pcele", "varoa"]].tolist() == [3, 4, 1]     # kopija nije brojana


def ocjene(grinja, odluka, p_cnn, izrez=None):
    izrez = izrez or [f"K_Slike6_{i}" for i in range(len(grinja))]
    return pd.DataFrame({"izrez": izrez, "odluka": odluka, "p_cnn": p_cnn, "grinja": grinja})


def test_ocjene_se_cisti_i_kopije_izbacuju():
    o = ocisti_ocjene(ocjene(["da ", "Ne", "nesiguran", "ne valja slika", "da"], ["varoa"] * 5, [0.9] * 5,
                             ["a", "b", "c", "d", "K_FajloviSaZelenimZutim_x"]))
    assert o.ocjena.tolist() == ["da", "ne", "nesigurno", "losa"]


def test_nepoznata_ocjena_je_greska():
    with pytest.raises(ValueError, match="mozda"):
        ocisti_ocjene(ocjene(["mozda"], ["varoa"], [0.9]))


def test_preciznost_bez_nesigurnih_i_losih():
    o = ocjene(["da", "da", "ne", "nesigurno", "da", "ne", "ne valja slika"],
               ["varoa", "varoa", "varoa", "provjeri ručno", "provjeri ručno", "provjeri ručno", "provjeri ručno"],
               [0.99, 0.80, 0.97, 0.96, 0.75, 0.99, 0.80])
    t = sazetak_ocjena(o, prag_cnn=0.72).set_index("grupa")
    assert t.loc["obje grane varoa", ["da", "ne", "preciznost"]].tolist() == [2, 1, 0.667]
    assert t.loc["CNN da, klasicna ne", ["da", "ne", "nesigurno", "losa"]].tolist() == [1, 1, 1, 1]
    assert t.loc["p_cnn >= 0.95", ["pcele", "da", "ne"]].tolist() == [4, 1, 2]
    assert t.loc["sve sa p_cnn >= prag", "pcele"] == 7
    assert 0 <= t.loc["sve sa p_cnn >= prag", "wilson_od"] <= t.loc["sve sa p_cnn >= prag", "preciznost"]

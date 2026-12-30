"""Poređenje verzija odluke za košnicu (#114)."""

import pandas as pd

from varoa.fuzija import NEMA, PROVJERI, VAROA
from varoa.kosnica import verzije as v


def test_odluke_svih_verzija():
    o = v.odluke(0.9, 0.95, True, 0.72, 0.93)
    assert o == {"samo_cnn": VAROA, "stara_fuzija": VAROA, "cnn_nova": VAROA, "cnn_nova_plus": VAROA,
                 "cnn_provjera": PROVJERI}
    o = v.odluke(0.9, 0.1, False, 0.72, 0.93)
    assert o == {"samo_cnn": VAROA, "stara_fuzija": PROVJERI, "cnn_nova": PROVJERI, "cnn_nova_plus": PROVJERI,
                 "cnn_provjera": PROVJERI}
    o = v.odluke(0.1, 0.95, True, 0.72, 0.93)
    assert o == {"samo_cnn": NEMA, "stara_fuzija": PROVJERI, "cnn_nova": NEMA, "cnn_nova_plus": PROVJERI,
                 "cnn_provjera": NEMA}
    o = v.odluke(0.1, 0.1, False, 0.72, 0.93)
    assert set(o.values()) == {NEMA}


def test_metrike():
    t = pd.DataFrame({"dio": ["train"] * 4, "oznaka": [1, 1, 0, 0],
                      **{ver: [VAROA, NEMA, VAROA, PROVJERI] for ver in v.OSNOVNE}})
    m = v.metrike(t).set_index("verzija").loc["cnn_nova"]
    assert (m.grinja, m.grinja_varoa, m.grinja_propusteno, m.lazno_varoa, m.lazno_provjeri) == (2, 1, 1, 1, 1)
    assert m.preciznost_varoa == 0.5 and m.odziv_varoa == 0.5 and m.odziv_nije_propusteno == 0.5
    assert m.za_rucnu_provjeru == 1


def test_broj_odluka_i_tabela():
    pcele = [{"izrez": "a", "p_cnn": 0.9, "skor_klasicno": 0.1}, {"izrez": "b", "p_cnn": 0.1, "skor_klasicno": 0.1},
             {"izrez": "c", "p_cnn": 0.9, "skor_klasicno": 0.1}]
    t = v.tabela_odluka(pcele, {"a": {"nova": True}, "b": {"nova": True}}, 0.72, 0.93)
    assert list(t.izrez) == ["a", "b"]                       # c nema rezultat nove grane → preskočena
    b = v.broj_odluka(t).set_index("verzija")
    assert b.loc["cnn_nova", VAROA] == 1 and b.loc["cnn_nova_plus", PROVJERI] == 1 and b.loc["samo_cnn", NEMA] == 1


def test_varijante_kao_verzije():
    assert "cnn_300_clahe" not in v.odluke(0.9, 0.1, True, 0.72, 0.93)
    o = v.odluke(0.9, 0.1, True, 0.72, 0.93, {"300_clahe": False, "300_clahe_sjaj": True})
    assert o["cnn_300_clahe"] == PROVJERI and o["cnn_300_clahe_sjaj"] == VAROA
    imena = v.varijante()
    assert imena["nova"] == "osnovna" and "nova_300_clahe_izduzenost" in imena
    t = pd.DataFrame([{"izrez": "a", "dio": "train", "oznaka": 1, **o}])
    assert set(v.verzije_tabele(t)) == set(v.OSNOVNE) | {"cnn_300_clahe", "cnn_300_clahe_sjaj"}


def test_prolazi_oblik():
    from varoa.kosnica.klasicno import prolazi_oblik
    assert prolazi_oblik({"odnos_osa": 1.5, "sjaj": 40}, {"max_odnos_osa": 1.7, "min_sjaj": 33})
    assert not prolazi_oblik({"odnos_osa": 1.9, "sjaj": 40}, {"max_odnos_osa": 1.7})
    assert not prolazi_oblik({"odnos_osa": float("nan")}, {"max_odnos_osa": 1.7})


def test_varijanta_bez_pravila_je_none():
    from varoa.kosnica import klasicno as nk
    p = nk.ucitaj_postavke()
    assert nk.varijanta(p)["duzina_tijela"] == 210
    sa = {**p, "varijante": {"x": {"duzina_tijela": 300, "pravila": p["pravila"]}, "y": {"pravila": None}}}
    assert nk.varijanta(sa, "x")["duzina_tijela"] == 300
    assert nk.varijanta(sa, "y") is None


def test_bez_kopija():
    t = pd.DataFrame({"original": ["Kosnica 1 01-08-2026/Slike6/a.jpg",
                                   "Kosnica 1 01-08-2026/FajloviSaZelenimZutim/a.jpg",
                                   "Kosnica 1 01-08-2026\\FajloviSaZelenimZutim\\b.jpg", "x/Slike7/c.jpg"],
                      "folder": ["Slike6", "FajloviSaZelenimZutim", "FajloviSaZelenimZutim", "Slike7"]})
    assert len(v.bez_kopija(t)) == 2
    assert len(v.bez_kopija(t.drop(columns="folder"))) == 2

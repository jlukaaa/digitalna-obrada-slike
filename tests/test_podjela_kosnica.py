"""Zajednička podjela naših pčela (#117, #114) – umjetne tabele, bez slika."""

import pandas as pd

from varoa.kosnica.podjela import dio, napravi_podjelu, sazetak_podjele

K1, K1B, K6, K7 = "Kosnica 1 01-08-2026", "Kosnica 1 31-08-2026", "Kosnica 6 28-07-2026", "Kosnica 7 07-08-2026"


def test_dio_po_kosnici_i_vremenu():
    assert dio(K6, "09:30") == "test"
    assert dio(K1, "09:20") == "val"
    assert dio(K1, "09:49") == "val"
    assert dio(K1, "09:50") == "train"                 # gornja granica nije uključena
    assert dio(K1B, "09:30") == "train"                # drugi dan iste košnice nije val
    assert dio(K7, "09:30") == "train"


def pcele():
    redovi = [  # izrez, kosnica, folder, vrijeme, odluka
        ("a", K1, "Slike6", "09:30", "varoa"), ("b", K1, "Slike6", "10:01", "provjeri ručno"),
        ("c", K6, "Slike7", "09:00", "provjeri ručno"), ("d", K1, "Slike6", "09:31", "provjeri ručno"),
        ("k", K1, "FajloviSaZelenimZutim", "09:30", "provjeri ručno"),
    ]
    redovi += [(f"n{i}", [K1, K6, K7][i % 3], "Slike6", ["09:25", "08:00", "10:30"][i % 3], "nema varoe")
               for i in range(30)]
    t = pd.DataFrame(redovi, columns=["izrez", "kosnica", "folder", "vrijeme", "odluka"])
    t["original"], t["dan"], t["okvir"], t["p_cnn"], t["skor_klasicno"] = t.izrez, "d", "(0, 0, 1, 1)", 0.5, 0.5
    return t


def ocjene():
    return pd.DataFrame({"izrez": ["a", "b", "c", "d", "K1_FajloviSaZelenimZutim_k"],
                         "grinja": ["da", "ne", "da", "nesigurno", "da"]})


def test_podjela_pregled_i_nasumicni():
    p = napravi_podjelu(pcele(), ocjene(), negativni={"train": 3, "val": 2, "test": 4})
    pregled = p[p.izvor == "pregled"].set_index("izrez")
    assert sorted(pregled.index) == ["a", "b", "c"]                  # bez 'nesigurno' i bez kopije
    assert pregled.loc[["a", "b", "c"], "oznaka"].tolist() == [1, 0, 1]
    assert pregled.loc[["a", "b", "c"], "dio"].tolist() == ["val", "train", "test"]
    nas = p[p.izvor == "nasumicno"]
    assert nas.groupby("dio").size().to_dict() == {"test": 4, "train": 3, "val": 2}
    assert (nas.oznaka == 0).all() and nas.izrez.str.startswith("n").all()
    assert not p.izrez.duplicated().any()


def test_podjela_je_ponovljiva_i_ne_trazi_vise_nego_ima():
    a = napravi_podjelu(pcele(), ocjene(), negativni={"train": 3, "val": 50, "test": 4}, seed=1)
    b = napravi_podjelu(pcele(), ocjene(), negativni={"train": 3, "val": 50, "test": 4}, seed=1)
    assert a.izrez.tolist() == b.izrez.tolist()
    assert (a[a.izvor == "nasumicno"].dio == "val").sum() == 10        # u val prozoru ih ima samo 10


def test_sazetak_podjele():
    s = sazetak_podjele(napravi_podjelu(pcele(), ocjene(), negativni={"train": 3, "val": 2, "test": 4}))
    s = s.set_index("dio")
    assert s.loc["val", ["varoa", "bez_varoe_pregled", "bez_varoe_nasumicno", "ukupno"]].tolist() == [1, 0, 2, 3]
    assert s.loc["train", "bez_varoe_pregled"] == 1
    assert list(s.index) == ["train", "val", "test"]

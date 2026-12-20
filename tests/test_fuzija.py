"""Testovi fuzije – umjetni podaci i netrenirani model, bez pravih slika."""

import pandas as pd
import pytest
from PIL import Image

from varoa.fuzija import cnn_po_slici, prag_potvrde, pravilo_i, PROVJERI, VAROA, odluka, prag_slaganja, rezime_odluka


def test_pravilo_i():
    t = pd.DataFrame({"p_cnn": [0.9, 0.9, 0.1, 0.1], "skor_klasicno": [0.8, 0.2, 0.8, 0.2]})
    assert pravilo_i(t, 0.5, 0.5).tolist() == [1, 0, 0, 0]       # uzbuna samo kad se obje slože


def test_pravilo_i_granice_ukljucene():
    t = pd.DataFrame({"p_cnn": [0.721], "skor_klasicno": [0.65]})
    assert pravilo_i(t, 0.721, 0.65).tolist() == [1]


def test_prag_potvrde():
    # 20 varoa sa skorovima 0.05, 0.10, … 1.00; 95 % od 20 = 19 → smije se izgubiti 1 → prag 0.10
    t = pd.DataFrame({"oznaka": [1] * 20 + [0] * 5,
                      "skor_klasicno": [i / 20 for i in range(1, 21)] + [0.99] * 5})
    prag = prag_potvrde(t, 0.95)
    assert prag == pytest.approx(0.10)
    varoe = t[t["oznaka"] == 1]
    assert (varoe["skor_klasicno"] >= prag).mean() >= 0.95       # zadrži bar 95 % varoa


def test_prag_potvrde_bez_varoa():
    t = pd.DataFrame({"oznaka": [0, 0], "skor_klasicno": [0.1, 0.9]})
    with pytest.raises(ValueError, match="Nema slika sa varoom"):
        prag_potvrde(t)


def test_cnn_po_slici(tmp_path):
    from varoa.model.arhitektura import napravi_model
    from varoa.podaci.dataset import KLASE

    for klasa, boja in (("bez_varoe", (200, 150, 50)), ("varoa", (120, 40, 30))):
        folder = tmp_path / "val" / klasa
        folder.mkdir(parents=True)
        for i in range(3):
            Image.new("RGB", (150, 300), boja).save(folder / f"{klasa}_{i}.png")

    model = napravi_model("resnet18", 2, pretreniran=False)
    meta = {"ime": "resnet18", "klase": list(KLASE), "velicina_slike": 32}
    t = cnn_po_slici(model, meta, tmp_path, "val")

    assert list(t.columns) == ["ime", "oznaka", "p_cnn"]
    assert len(t) == 6
    assert t["oznaka"].sum() == 3
    # svako ime odgovara svojoj oznaci (redoslijed se nije pomiješao)
    assert all((r.oznaka == 1) == r.ime.startswith("varoa") for r in t.itertuples())
    assert t["p_cnn"].between(0, 1).all()

def test_odluka():
    t = pd.DataFrame({"p_cnn": [0.9, 0.1, 0.9, 0.1], "skor_klasicno": [0.8, 0.2, 0.2, 0.8]})
    assert odluka(t, 0.5, 0.5).tolist() == ["varoa", "nema varoe", "provjeri ručno", "provjeri ručno"]


def test_odluka_varoa_isto_kao_pravilo_i():
    # "varoa" iz tri odgovora mora biti tačno isto što i pravilo I
    t = pd.DataFrame({"p_cnn": [0.9, 0.9, 0.2, 0.6, 0.4], "skor_klasicno": [0.7, 0.3, 0.9, 0.5, 0.1]})
    assert ((odluka(t, 0.5, 0.5) == VAROA).astype(int) == pravilo_i(t, 0.5, 0.5)).all()


def test_prag_slaganja():
    # CNN: prve tri varoa, zadnje tri ne; na pragu 0.55 se klasična grana slaže za svih šest
    t = pd.DataFrame({"p_cnn": [0.9, 0.9, 0.9, 0.1, 0.1, 0.1],
                      "skor_klasicno": [0.6, 0.7, 0.8, 0.3, 0.4, 0.5]})
    prag = prag_slaganja(t, 0.5, [0.35, 0.45, 0.55, 0.65, 0.75])
    assert prag == 0.55
    assert (odluka(t, 0.5, prag) == PROVJERI).sum() == 0

def test_odluka_siguran_cnn():
    # CNN 0.99 i 0.8, klasika ne → bez pravila obje "provjeri", sa pravilom 0.95 samo prva "varoa"
    t = pd.DataFrame({"p_cnn": [0.99, 0.8, 0.1], "skor_klasicno": [0.2, 0.2, 0.9]})
    assert odluka(t, 0.5, 0.5).tolist() == [PROVJERI, PROVJERI, PROVJERI]
    assert odluka(t, 0.5, 0.5, prag_sigurnog_cnn=0.95).tolist() == [VAROA, PROVJERI, PROVJERI]

def test_odluka_siguran_cnn_ispod_praga_greska():
    t = pd.DataFrame({"p_cnn": [0.9], "skor_klasicno": [0.2]})
    with pytest.raises(ValueError, match="prag_sigurnog_cnn"):
        odluka(t, 0.7, 0.5, prag_sigurnog_cnn=0.6)

def test_rezime_odluka():
    # 3 varoe (CNN i klasika da, CNN da/klasika ne, obje ne) i 2 bez varoe (obje ne, klasika da)
    t = pd.DataFrame({"oznaka": [1, 1, 1, 0, 0],
                      "p_cnn": [0.9, 0.9, 0.1, 0.1, 0.1],
                      "skor_klasicno": [0.9, 0.1, 0.1, 0.1, 0.9]})
    r = rezime_odluka(t, 0.5, 0.5)
    brojevi = (r["varoa_tacno"], r["nema_tacno"], r["lazne_uzbune"], r["promasene"], r["provjeri_rucno"])
    assert brojevi == (1, 1, 0, 1, 2)
    assert r["preciznost"] == 1.0
    assert r["odziv"] == pytest.approx(1 / 3)

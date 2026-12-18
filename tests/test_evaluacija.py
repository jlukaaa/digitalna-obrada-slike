"""Testovi za izbor praga, evaluaciju i predikciju – samo sintetičke slike."""

import csv

import pytest
from PIL import Image

from varoa.evaluacija import evaluiraj
from varoa.metrike import izaberi_prag
from varoa.model.arhitektura import napravi_model
from varoa.model.checkpoint import sacuvaj, ucitaj
from varoa.podaci.dataset import KLASE
from varoa.predikcija import Rezultat, predvidi

META = {"ime": "resnet18", "klase": list(KLASE), "velicina_slike": 32, "pretreniran": False}


# ---------- izaberi_prag ----------

def test_izaberi_prag():
    oznake = [1, 1, 1, 0, 0, 0]
    p = [0.95, 0.9, 0.4, 0.85, 0.3, 0.1]
    izbor = izaberi_prag(oznake, p, 0.95)
    assert izbor["prag"] == 0.9          # niži pragovi bi uključili lažnu uzbunu 0.85
    assert izbor["fp"] == 0
    assert izbor["tp"] == 2


def test_izaberi_prag_kod_izjednacenja_uzima_visi():
    # pragovi 0.3 i 0.8 oba hvataju sve varoe (odziv 1.0) uz P >= 0.6 → uzima se viši
    izbor = izaberi_prag([1, 1, 0, 0], [0.9, 0.8, 0.3, 0.1], 0.6)
    assert izbor["prag"] == 0.8


def test_izaberi_prag_nema_rjesenja():
    assert izaberi_prag([1, 0], [0.2, 0.9], 0.95) is None


# ---------- evaluiraj ----------

@pytest.fixture
def skup_i_model(tmp_path):
    """Mali dataset (val i test, 3 + 3 slike) i netrenirani model sačuvan na disk."""
    korijen = tmp_path / "dataset"
    for dio in ("val", "test"):
        for klasa, boja in (("bez_varoe", (200, 150, 50)), ("varoa", (120, 40, 30))):
            folder = korijen / dio / klasa
            folder.mkdir(parents=True)
            for i in range(3):
                Image.new("RGB", (150, 300), boja).save(folder / f"{i}.png")
    putanja = tmp_path / "model.pt"
    sacuvaj(napravi_model("resnet18", 2, pretreniran=False), putanja, dict(META))
    return korijen, putanja


def test_evaluiraj_val(skup_i_model, tmp_path):
    korijen, putanja = skup_i_model
    folder = tmp_path / "rez"
    redovi = evaluiraj(putanja, {"dataset": korijen}, uredjaj="cpu", folder=folder, min_preciznost=0.0)

    assert [r["dio"] for r in redovi] == ["val", "val"]
    assert (folder / "cnn_metrike_val.csv").exists()
    assert not (folder / "cnn_metrike_test.csv").exists()      # test se ne dira bez --test
    _, meta = ucitaj(putanja)
    assert meta["prag"] == pytest.approx(redovi[1]["prag"])    # prag upisan u model


def test_evaluiraj_test(skup_i_model, tmp_path):
    korijen, putanja = skup_i_model
    folder = tmp_path / "rez"
    redovi = evaluiraj(putanja, {"dataset": korijen}, test=True, uredjaj="cpu", folder=folder,
                       min_preciznost=0.0)

    assert [r["dio"] for r in redovi] == ["val", "val", "test", "test"]
    assert redovi[3]["prag"] == redovi[1]["prag"]               # na testu prag sa val, ne novi
    with open(folder / "cnn_metrike_test.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 4


# ---------- predvidi ----------

def test_predvidi_bez_praga_koristi_05(skup_i_model):
    _, putanja = skup_i_model
    model, meta = ucitaj(putanja)
    r = predvidi(Image.new("RGB", (150, 300), (200, 150, 50)), model, meta)
    assert isinstance(r, Rezultat)
    assert r.klasa in KLASE
    assert 0.0 <= r.vjerovatnoca <= 1.0
    assert r.prag == 0.5                                        # model još nije evaluiran


def test_predvidi_prima_putanju(skup_i_model, tmp_path):
    _, putanja = skup_i_model
    model, meta = ucitaj(putanja)
    slika = tmp_path / "pcela.png"
    Image.new("RGB", (150, 300), (120, 40, 30)).save(slika)
    assert predvidi(slika, model, meta).klasa in KLASE


def test_predvidi_koristi_prag_iz_modela(skup_i_model):
    _, putanja = skup_i_model
    model, meta = ucitaj(putanja)
    slika = Image.new("RGB", (150, 300), (120, 40, 30))

    meta["prag"] = 0.0
    assert predvidi(slika, model, meta).klasa == "varoa"
    meta["prag"] = 1.01
    assert predvidi(slika, model, meta).klasa == "bez_varoe"

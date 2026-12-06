"""Test treninga na malom nacrtanom skupu (CPU, bez preuzimanja težina)."""

import csv

import pytest
from PIL import Image

from varoa.model.checkpoint import ucitaj
from varoa.trening import treniraj

POSTAVKE = {
    "model": {"ime": "resnet18", "pretreniran": False},
    "podaci": {"velicina_slike": 32, "klase": ["bez_varoe", "varoa"]},
    "trening": {"epohe": 2, "batch": 4, "lr": 0.001, "seed": 42},
}


@pytest.fixture
def mali_skup(tmp_path):
    """train: 6 + 6 slika, val: 4 + 4 slike, jednobojne (narandžasta / tamnocrvena)."""
    for dio, n in (("train", 6), ("val", 4)):
        for klasa, boja in (("bez_varoe", (200, 150, 50)), ("varoa", (120, 40, 30))):
            folder = tmp_path / "dataset" / dio / klasa
            folder.mkdir(parents=True)
            for i in range(n):
                Image.new("RGB", (150, 300), boja).save(folder / f"{i}.png")
    return tmp_path


def test_treniraj_snima_model_i_tok(mali_skup):
    putanje = {"dataset": mali_skup / "dataset", "modeli": mali_skup / "modeli"}
    putanja = treniraj(POSTAVKE, putanje, uredjaj="cpu", folder_toka=mali_skup / "tok")

    assert putanja.is_file()
    model, meta = ucitaj(putanja)
    assert meta["klase"] == ["bez_varoe", "varoa"]
    assert meta["epoha"] in (1, 2)

    tokovi = list((mali_skup / "tok").glob("trening_*.csv"))
    assert len(tokovi) == 1
    with open(tokovi[0], encoding="utf-8") as f:
        redovi = list(csv.DictReader(f))
    assert [int(r["epoha"]) for r in redovi] == [1, 2]

"""Testovi fuzije – umjetni podaci i netrenirani model, bez pravih slika."""

import pandas as pd
from PIL import Image

from varoa.fuzija import cnn_po_slici, pravilo_i


def test_pravilo_i():
    t = pd.DataFrame({"p_cnn": [0.9, 0.9, 0.1, 0.1], "broj_kandidata": [2, 0, 3, 0]})
    assert pravilo_i(t, 0.5).tolist() == [1, 0, 0, 0]


def test_pravilo_i_granica_ukljucena():
    t = pd.DataFrame({"p_cnn": [0.721], "broj_kandidata": [1]})
    assert pravilo_i(t, 0.721).tolist() == [1]


def test_pravilo_i_min_kandidata():
    t = pd.DataFrame({"p_cnn": [0.9, 0.9], "broj_kandidata": [1, 2]})
    assert pravilo_i(t, 0.5, min_kandidata=2).tolist() == [0, 1]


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

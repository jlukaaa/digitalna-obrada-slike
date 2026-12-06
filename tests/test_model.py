"""Testovi modela i snimanja/učitavanja (bez preuzimanja ImageNet težina)."""

import pytest
import torch

from varoa.model.arhitektura import napravi_model
from varoa.model.checkpoint import sacuvaj, ucitaj

META = {"ime": "resnet18", "klase": ["bez_varoe", "varoa"], "velicina_slike": 224}


def test_izlaz_modela():
    model = napravi_model(pretreniran=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 2)


def test_broj_klasa():
    model = napravi_model(broj_klasa=3, pretreniran=False)
    assert model.fc.out_features == 3


def test_nepoznata_arhitektura():
    with pytest.raises(ValueError, match="Nepoznata arhitektura"):
        napravi_model("vgg16", pretreniran=False)


def test_sacuvaj_pa_ucitaj(tmp_path):
    model = napravi_model(pretreniran=False).eval()
    putanja = tmp_path / "modeli" / "m.pt"           # folder "modeli" još ne postoji
    sacuvaj(model, putanja, META)

    model2, meta2 = ucitaj(putanja)
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), model2(x))
    assert meta2 == META
    assert model2.training is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="nema grafičke kartice")
def test_ucitaj_na_gpu(tmp_path):
    putanja = tmp_path / "m.pt"
    sacuvaj(napravi_model(pretreniran=False), putanja, META)

    model, _ = ucitaj(putanja, uredjaj="cuda")
    assert next(model.parameters()).device.type == "cuda"

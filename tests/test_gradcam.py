"""Testovi Grad-CAM-a (model sa nasumičnim težinama, bez preuzimanja)."""

import numpy as np
import torch

from varoa.model.arhitektura import napravi_model
from varoa.model.gradcam import grad_cam, naprijed_sa_mapama, preklop


def test_naprijed_sa_mapama_daje_isto_kao_model():
    model = napravi_model(pretreniran=False).eval()
    x = torch.randn(1, 3, 224, 224)
    mape, izlaz = naprijed_sa_mapama(model, x)
    assert mape.shape == (1, 512, 7, 7)
    with torch.no_grad():
        assert torch.allclose(izlaz, model(x), atol=1e-5)


def test_grad_cam_mapa_i_vjerovatnoca():
    model = napravi_model(pretreniran=False)
    mapa, p = grad_cam(model, torch.randn(1, 3, 224, 224))
    assert mapa.shape == (7, 7)
    assert mapa.min() >= 0 and mapa.max() <= 1
    assert 0 <= p <= 1


def test_preklop():
    slika = np.full((300, 150, 3), 100, dtype=np.uint8)
    mapa = np.random.rand(7, 7)
    rezultat = preklop(slika, mapa)
    assert rezultat.shape == slika.shape
    assert rezultat.dtype == np.uint8
    assert np.array_equal(preklop(slika, mapa, providnost=0.0), slika)

"""Doučavanje CNN-a (#117) – umjetne slike i mali model bez preuzimanja težina."""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from varoa.doucavanje import (
    SkupKosnice, doucaj, mjesavina, nacin_ucenja, nadji_izreze, prag_kosnice, tezine, zamrzni,
)
from varoa.model.arhitektura import napravi_model
from varoa.podaci.transformacije import za_evaluaciju


def izrezi(tmp_path, broj=6):
    rng = np.random.default_rng(0)
    for i in range(broj):
        folder = tmp_path / ("varoa" if i % 2 else "nema_varoe")
        folder.mkdir(exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (60, 30, 3), dtype=np.uint8)).save(folder / f"iz{i}_prevod.png")
        Image.fromarray(np.zeros((60, 30, 3), np.uint8)).save(folder / f"iz{i}_original.jpg")
    return nadji_izreze(tmp_path)


def test_nadji_izreze_samo_prevedene(tmp_path):
    nadjeni = izrezi(tmp_path)
    assert sorted(nadjeni) == [f"iz{i}" for i in range(6)]
    assert all(p.name.endswith("_prevod.png") for p in nadjeni.values())


def test_skup_kosnice(tmp_path):
    podjela = pd.DataFrame({"izrez": ["iz1", "iz2", "iz3"], "oznaka": [1, 0, 1]})
    skup = SkupKosnice(podjela, izrezi(tmp_path), za_evaluaciju(32))
    x, y = skup[0]
    assert len(skup) == 3 and skup.targets == [1, 0, 1]
    assert tuple(x.shape) == (3, 32, 32) and y == 1


def test_skup_kosnice_javlja_izrez_bez_slike(tmp_path):
    with pytest.raises(FileNotFoundError, match="nema prevedene slike"):
        SkupKosnice(pd.DataFrame({"izrez": ["iz1", "nepostoji"], "oznaka": [1, 0]}), izrezi(tmp_path))


def test_mjesavina_i_tezine(tmp_path):
    kos = SkupKosnice(pd.DataFrame({"izrez": ["iz1", "iz2"], "oznaka": [1, 0]}), izrezi(tmp_path))

    class Ba(torch.utils.data.Dataset):
        targets = [0, 0, 0, 1]
        def __len__(self):
            return 4
        def __getitem__(self, i):
            return torch.zeros(1), self.targets[i]

    skup, oznake = mjesavina(Ba(), kos, ponavljanje=3)
    assert len(skup) == 4 + 2 * 3 and oznake == [0, 0, 0, 1] + [1, 0] * 3
    t = tezine(oznake)                                   # 6 bez varoe, 4 varoa
    assert torch.allclose(t, torch.tensor([10 / 12, 10 / 8]))


@pytest.mark.parametrize("varijanta, uce", [("fc", {"fc"}), ("layer4", {"layer4", "fc"})])
def test_zamrzni(varijanta, uce):
    model = napravi_model("resnet18", 2, pretreniran=False)
    zamrzni(model, varijanta)
    for ime, p in model.named_parameters():
        assert p.requires_grad == (ime.split(".")[0] in uce), ime


def test_zamrznuti_batchnorm_ne_mijenja_prosjeke():
    model = napravi_model("resnet18", 2, pretreniran=False)
    uce = zamrzni(model, "fc")
    nacin_ucenja(model, uce)
    prije = model.bn1.running_mean.clone()
    model(torch.randn(4, 3, 64, 64))
    assert torch.equal(prije, model.bn1.running_mean)
    assert model.fc.training and not model.layer1.training


def test_prag_kosnice_bez_uslova_uzima_max_f05():
    oznake, p = [1, 1, 0, 0, 1], [0.9, 0.6, 0.7, 0.2, 0.3]
    izbor = prag_kosnice(oznake, p, min_preciznost=0.95)
    assert izbor["pravilo"] == "P >= 0.95" and izbor["prag"] == 0.9
    izbor = prag_kosnice([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5])       # nijedan prag nema P >= 0.95
    assert izbor["pravilo"] == "max F0.5" and izbor["prag"] == 0.5


def test_doucaj_vraca_najbolju_epohu(tmp_path):
    torch.manual_seed(0)
    podjela = pd.DataFrame({"izrez": [f"iz{i}" for i in range(6)], "oznaka": [i % 2 for i in range(6)]})
    skup = SkupKosnice(podjela, izrezi(tmp_path), za_evaluaciju(32))
    loader = DataLoader(skup, batch_size=3)
    model = napravi_model("resnet18", 2, pretreniran=False)
    prije = model.conv1.weight.clone()
    model, tok = doucaj(model, loader, loader, nn.CrossEntropyLoss(), "fc", epohe=2, lr=1e-3, uredjaj="cpu")
    assert [r["epoha"] for r in tok] == [1, 2] and not model.training
    assert torch.equal(prije, model.conv1.weight)             # zamrznuti dio se nije mijenjao

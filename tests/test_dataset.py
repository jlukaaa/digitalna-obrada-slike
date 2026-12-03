"""Testovi transformacija i ucitavanja skupa na umjetnim slikama."""

import pytest
import torch
from PIL import Image

from varoa.podaci.dataset import tezine_klasa, ucitaj_skup
from varoa.podaci.transformacije import SIVA, DopuniDoKvadrata, za_evaluaciju, za_trening


def test_dopuna_uspravne_slike():
    slika = Image.new("RGB", (150, 300), (200, 150, 50))
    kvadrat = DopuniDoKvadrata()(slika)

    assert kvadrat.size == (300, 300)
    assert kvadrat.getpixel((5, 150)) == SIVA
    assert kvadrat.getpixel((150, 150)) == (200, 150, 50)


def test_dopuna_neparne_razlike():
    slika = Image.new("RGB", (300, 151))
    kvadrat = DopuniDoKvadrata()(slika)

    assert kvadrat.size == (300, 300)


def test_evaluacija_daje_ulaz_za_mrezu():
    slika = Image.new("RGB", (150, 300))
    tenzor = za_evaluaciju()(slika)

    assert tenzor.shape == (3, 224, 224)


def test_ucitaj_skup_i_tezine(tmp_path):
    # napravi lažni skup: 6 slika bez_varoe i 2 slike varoa
    for klasa, broj in [("bez_varoe", 6), ("varoa", 2)]:
        folder = tmp_path / "train" / klasa
        folder.mkdir(parents=True)
        for i in range(broj):
            Image.new("RGB", (150, 300)).save(folder / f"{i}.jpeg")

    skup = ucitaj_skup(tmp_path, "train")
    assert len(skup) == 8

    tezine = tezine_klasa(skup)
    assert torch.allclose(tezine, torch.tensor([8 / (2 * 6), 8 / (2 * 2)], dtype=torch.float32))


def test_nema_foldera(tmp_path):
    with pytest.raises(FileNotFoundError):
        ucitaj_skup(tmp_path, "val")


def test_trening_daje_ulaz_za_mrezu_i_mijenja_sliku():
    slika = Image.new("RGB", (150, 300), (200, 150, 50))
    slika.paste((40, 120, 200), (0, 0, 75, 150))  # plavi dio gore lijevo, da se okretanje vidi

    t = za_trening()
    torch.manual_seed(0)  # iste "nasumične" vrijednosti pri svakom pokretanju
    rezultati = [t(slika) for _ in range(5)]

    assert rezultati[0].shape == (3, 224, 224)
    assert any(not torch.equal(rezultati[0], r) for r in rezultati[1:])

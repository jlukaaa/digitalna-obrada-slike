"""Testovi pripreme skupa na umjetnom ``data.json`` i praznim "slikama"."""

import csv
import json

import pytest

from varoa.podaci.priprema import klasa_slike, podijeli, pripremi


def _oznake(varroa=False, pollen=False, wasps=False, cooling=False):
    return {"varroa": varroa, "pollen": pollen, "wasps": wasps, "cooling": cooling}


@pytest.mark.parametrize("oznake, ocekivano", [
    (_oznake(), "bez_varoe"),
    (_oznake(pollen=True), "bez_varoe"),
    (_oznake(cooling=True), "bez_varoe"),
    (_oznake(varroa=True), "varoa"),
    (_oznake(varroa=True, pollen=True), "varoa"),
    (_oznake(wasps=True), None),
    (_oznake(wasps=True, pollen=True, cooling=True), None),
])
def test_klasa_slike(oznake, ocekivano):
    assert klasa_slike(oznake) == ocekivano


def test_podjela_udjeli_i_bez_preklapanja():
    imena = {"varoa": [f"v{i}.jpeg" for i in range(100)],
             "bez_varoe": [f"b{i}.jpeg" for i in range(400)]}
    redovi = podijeli(imena)
    assert len(redovi) == 500
    assert len({ime for ime, _, _ in redovi}) == 500          # svaka slika tačno jednom
    broj = {(k, d): 0 for k in imena for d in ("train", "val", "test")}
    for _, k, d in redovi:
        broj[(k, d)] += 1
    assert (broj[("varoa", "train")], broj[("varoa", "val")], broj[("varoa", "test")]) == (70, 15, 15)
    assert (broj[("bez_varoe", "train")], broj[("bez_varoe", "val")], broj[("bez_varoe", "test")]) == (280, 60, 60)


def test_podjela_ponovljiva():
    imena = {"varoa": [f"v{i}" for i in range(50)], "bez_varoe": [f"b{i}" for i in range(50)]}
    obrnuto = {k: list(reversed(v)) for k, v in imena.items()}
    assert podijeli(imena, seed=1) == podijeli(obrnuto, seed=1)
    assert podijeli(imena, seed=1) != podijeli(imena, seed=2)


@pytest.fixture
def izvor(tmp_path):
    folder = tmp_path / "bee_dataset"
    (folder / "images_300").mkdir(parents=True)
    oznake = {}
    for i in range(20):
        oznake[f"v{i}.jpeg"] = _oznake(varroa=True)
        oznake[f"b{i}.jpeg"] = _oznake(pollen=i % 2 == 0)
    for i in range(5):
        oznake[f"o{i}.jpeg"] = _oznake(wasps=True)
    oznake["nema.jpeg"] = _oznake()                  # u JSON-u, ali bez fajla
    for ime in oznake:
        if ime != "nema.jpeg":
            (folder / "images_300" / ime).write_bytes(b"x")
    (folder / "data.json").write_text(json.dumps(oznake), encoding="utf-8")
    return folder


def test_pripremi(izvor, tmp_path):
    cilj = tmp_path / "dataset"
    brojevi = pripremi(izvor, cilj, prag=None)

    assert sum(brojevi.values()) == 40                       # bez osa i bez slike koja nedostaje
    assert brojevi[("train", "varoa")] == 14
    assert (cilj / "train" / "varoa").is_dir()
    assert not list(cilj.rglob("o*.jpeg"))                   # ose izbačene
    with open(cilj / "podjela.csv", encoding="utf-8") as f:
        redovi = list(csv.DictReader(f))
    assert len(redovi) == 40
    for r in redovi:
        assert (cilj / r["dio"] / r["klasa"] / r["ime"]).is_file()


def test_pripremi_ne_prepisuje_bez_dozvole(izvor, tmp_path):
    cilj = tmp_path / "dataset"
    pripremi(izvor, cilj, prag=None)
    with pytest.raises(FileExistsError, match="--prepisi"):
        pripremi(izvor, cilj, prag=None)
    pripremi(izvor, cilj, seed=7, prepisi=True, prag=None)
    assert sum(1 for _ in cilj.rglob("*.jpeg")) == 40


def test_pripremi_izbacuje_slike_sa_premalim_tijelom(tmp_path):
    import cv2
    import numpy as np
    from PIL import Image

    from varoa.klasicno.predobrada import ucitaj_postavke

    pozadina = (136, 220, 184)
    folder = tmp_path / "bee_dataset"
    (folder / "images_300").mkdir(parents=True)
    oznake = {}
    for i in range(6):                                   # normalne pčele: tijelo ~ 40% slike
        slika = np.full((300, 150, 3), pozadina, dtype=np.uint8)
        cv2.ellipse(slika, (75, 150), (45, 110), 0, 0, 360, (150, 90, 40), -1)
        Image.fromarray(slika).save(folder / "images_300" / f"p{i}.png")
        oznake[f"p{i}.png"] = _oznake(varroa=i < 3)
    mala = np.full((300, 150, 3), pozadina, dtype=np.uint8)   # "sklupčana" pčela: ~ 5% slike
    cv2.circle(mala, (75, 150), 25, (60, 50, 50), -1)
    Image.fromarray(mala).save(folder / "images_300" / "mala.png")
    oznake["mala.png"] = _oznake()
    (folder / "data.json").write_text(json.dumps(oznake), encoding="utf-8")

    cilj = tmp_path / "dataset"
    brojevi = pripremi(folder, cilj, postavke=ucitaj_postavke())

    assert sum(brojevi.values()) == 6                    # mala je izbačena
    assert not list(cilj.rglob("mala.png"))
    with open(cilj / "nepogodne.csv", encoding="utf-8") as f:
        redovi = list(csv.DictReader(f))
    assert [r["ime"] for r in redovi] == ["mala.png"]

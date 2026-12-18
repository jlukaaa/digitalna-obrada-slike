"""Testovi pripreme skupa na umjetnom ``data.json`` i praznim "slikama"."""

import csv
import json
from collections import Counter

import pytest

from varoa.podaci.priprema import (
    klasa_slike, fiksno_iz_51, otisak_podjele, podijeli, podijeli_po_grupama, pripremi, ucitaj_fiksno_train,
)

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

# ---------- podjela po grupama (#76) ----------

def _po_grupama(broj_grupa=100, velicina=3, udio_varoe=0.2):
    """Umjetni skup: ``broj_grupa`` grupa po ``velicina`` slika; svaka grupa je jedne klase."""
    imena, klase, grupe = [], [], []
    for g in range(broj_grupa):
        klasa = "varoa" if g < broj_grupa * udio_varoe else "bez_varoe"
        for k in range(velicina):
            imena.append(f"g{g:03d}_{k}.jpeg")
            klase.append(klasa)
            grupe.append(g)
    return imena, klase, grupe


def test_podjela_po_grupama_grupa_ostaje_zajedno():
    imena, klase, grupe = _po_grupama()
    redovi = podijeli_po_grupama(imena, klase, grupe)
    dio = {ime: d for ime, _, d in redovi}
    for g in set(grupe):
        assert len({dio[ime] for ime, gg in zip(imena, grupe) if gg == g}) == 1


def test_podjela_po_grupama_udjeli_bez_grupa():
    # svaka slika svoja grupa → isti udjeli kao obična stratifikovana podjela
    imena = [f"v{i}.jpeg" for i in range(100)] + [f"b{i}.jpeg" for i in range(400)]
    klase = ["varoa"] * 100 + ["bez_varoe"] * 400
    redovi = podijeli_po_grupama(imena, klase, list(range(500)))
    broj = Counter((k, d) for _, k, d in redovi)
    assert (broj[("varoa", "train")], broj[("varoa", "val")], broj[("varoa", "test")]) == (70, 15, 15)
    assert (broj[("bez_varoe", "train")], broj[("bez_varoe", "val")], broj[("bez_varoe", "test")]) == (280, 60, 60)


def test_podjela_po_grupama_velika_i_fiksna_grupa_u_train():
    imena, klase, grupe = _po_grupama()
    grupe = [0 if g < 10 else g for g in grupe]           # grupe 0–9 spojene u jednu od 30 slika
    redovi = podijeli_po_grupama(imena, klase, grupe, max_grupa=20, fiksno_train={"g050_1.jpeg"})
    dio = {ime: d for ime, _, d in redovi}
    assert all(dio[f"g{g:03d}_{k}.jpeg"] == "train" for g in range(10) for k in range(3))
    assert all(dio[f"g050_{k}.jpeg"] == "train" for k in range(3))   # cijela grupa fiksne slike


def test_podjela_po_grupama_ponovljiva():
    imena, klase, grupe = _po_grupama()
    obrnuto = (imena[::-1], klase[::-1], [max(grupe) - g for g in grupe[::-1]])   # drugi redoslijed i brojevi grupa
    assert podijeli_po_grupama(imena, klase, grupe, seed=1) == podijeli_po_grupama(*obrnuto, seed=1)
    assert podijeli_po_grupama(imena, klase, grupe, seed=1) != podijeli_po_grupama(imena, klase, grupe, seed=2)


def test_otisak_podjele():
    redovi = [("a.jpeg", "varoa", "train"), ("b.jpeg", "bez_varoe", "val")]
    assert otisak_podjele(redovi) == otisak_podjele(list(redovi))
    assert len(otisak_podjele(redovi)) == 12
    assert otisak_podjele(redovi) != otisak_podjele([("a.jpeg", "varoa", "test"), redovi[1]])


def test_ucitaj_fiksno_train(tmp_path):
    assert ucitaj_fiksno_train(tmp_path / "nema.csv") == frozenset()
    fajl = tmp_path / "oznake.csv"
    fajl.write_text("ime,klasa\na.jpeg,varoa\na.jpeg,varoa\nb.jpeg,polen\n", encoding="utf-8")
    assert ucitaj_fiksno_train(fajl) == {"a.jpeg", "b.jpeg"}       # ista slika dvaput → jednom


def _uzorak(seed):
    """"Pčela": krupne nasumične mrlje 150 × 300 (različit seed = različita pčela)."""
    import numpy as np
    from PIL import Image

    malo = np.random.default_rng(seed).integers(0, 201, (16, 8), dtype=np.uint8)
    siva = Image.fromarray(malo).resize((150, 300), Image.Resampling.BILINEAR)
    return np.stack([np.asarray(siva)] * 3, axis=-1)


def test_pripremi_drzi_skoro_iste_slike_zajedno(tmp_path):
    import numpy as np
    from PIL import Image

    folder = tmp_path / "bee_dataset"
    (folder / "images_300").mkdir(parents=True)
    oznake = {}
    for p in range(20):                                    # 20 "pčela", svaka u 3 skoro ista kadra
        osnova = _uzorak(p)
        for k in range(3):
            sum_ = np.random.default_rng(100 * p + k).normal(0, 3, osnova.shape)
            kadar = np.clip(osnova + sum_, 0, 255).astype(np.uint8)
            ime = f"p{p:02d}_{k}.png"
            Image.fromarray(kadar).save(folder / "images_300" / ime)
            oznake[ime] = _oznake(varroa=p < 5)
    (folder / "data.json").write_text(json.dumps(oznake), encoding="utf-8")

    cilj = tmp_path / "dataset"
    pripremi(folder, cilj)                                 # prag 0.94, bez provjere tijela

    with open(cilj / "podjela.csv", encoding="utf-8") as f:
        redovi = list(csv.DictReader(f))
    assert len(redovi) == 60
    po_pceli = {}
    for r in redovi:
        po_pceli.setdefault(r["ime"][:3], set()).add((r["dio"], r["grupa"]))
    assert len(po_pceli) == 20
    assert all(len(v) == 1 for v in po_pceli.values())     # sva 3 kadra: isti dio i ista grupa
    assert len({r["grupa"] for r in redovi}) == 20         # različite pčele nisu spojene

def test_fiksno_iz_51_bez_fajla_greska(tmp_path):
    with pytest.raises(FileNotFoundError, match="--bez-51"):
        fiksno_iz_51(tmp_path / "nema.csv")


def test_fiksno_iz_51_namjerno_bez_fajla(tmp_path):
    assert fiksno_iz_51(tmp_path / "nema.csv", bez_51=True) == frozenset()


def test_fiksno_iz_51_sa_fajlom(tmp_path):
    fajl = tmp_path / "oznake.csv"
    fajl.write_text("ime,klasa\na.jpeg,varoa\n", encoding="utf-8")
    assert fiksno_iz_51(fajl) == {"a.jpeg"}

def test_priprema_ne_cita_fajl_koji_raste():
    # #94: podjela ne smije zavisiti od oznaka koje se dopisuju (oznake_lokalno.csv)
    from varoa.klasicno.oznacavanje import FAJL
    from varoa.podaci.priprema import FAJL_FIKSNO

    assert FAJL_FIKSNO != FAJL

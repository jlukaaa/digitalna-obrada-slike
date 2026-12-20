"""Testovi ručne provjere oznaka (#59): uzorak, upis odgovora, rezime i interval."""

import pytest

from varoa.podaci.provjera_oznaka import (
    DODATNO, UZORAK, dodatne, ponisti_zadnju, preostale, rezime, ucitaj, upisi, uzorak, wilson, za_ponovni_pregled,
)


def _podjela():
    redovi = [{"ime": f"v{i}.jpeg", "klasa": "varoa", "dio": "test"} for i in range(150)]
    redovi += [{"ime": f"b{i}.jpeg", "klasa": "bez_varoe", "dio": "test"} for i in range(600)]
    redovi += [{"ime": f"t{i}.jpeg", "klasa": "varoa", "dio": "train"} for i in range(50)]
    redovi += [{"ime": "x.jpeg", "klasa": "bez_varoe", "dio": "val"}]
    return redovi


def test_uzorak_po_klasi_izmijesan_i_ponovljiv():
    u = uzorak(_podjela())
    assert len(u) == 200 and [s["redni"] for s in u] == list(range(1, 201))
    assert sum(s["oznaka"] == "varoa" for s in u) == 100
    assert all(s["dio"] == "test" and s["skup"] == UZORAK for s in u)
    assert len({s["ime"] for s in u}) == 200
    prvih20 = [s["oznaka"] for s in u[:20]]
    assert 0 < prvih20.count("varoa") < 20                   # klase su izmiješane
    assert u == uzorak(_podjela())                           # isti seed → isti uzorak
    assert u != uzorak(_podjela(), seed=7)
    with pytest.raises(ValueError):
        uzorak(_podjela(), po_klasi=200)


def test_dodatne_iz_drugog_dijela():
    d = dodatne(["x.jpeg"], _podjela(), "val")
    assert d == [{"redni": 1001, "skup": DODATNO, "dio": "val", "ime": "x.jpeg", "oznaka": "bez_varoe"}]
    with pytest.raises(ValueError):
        dodatne(["v1.jpeg"], _podjela(), "val")


def test_upis_zamjena_ponistavanje_i_preostale(tmp_path):
    fajl = tmp_path / "pregled.csv"
    u = uzorak(_podjela())[:3]
    upisi(fajl, u[0], "varoa", "polen")
    upisi(fajl, u[1], "nesigurno")
    upisi(fajl, u[0], "bez_varoe")                           # ista slika: zamjena, ne novi red
    redovi = ucitaj(fajl)
    assert len(redovi) == 2 and redovi[0]["procjena"] == "bez_varoe" and redovi[0]["napomena"] == ""
    assert preostale(u, fajl) == [u[2]]
    assert ponisti_zadnju(fajl) == u[1]["ime"] and len(ucitaj(fajl)) == 1
    assert ponisti_zadnju(fajl, DODATNO) is None             # u skupu "dodatno" nema odgovora
    with pytest.raises(ValueError):
        upisi(fajl, u[2], "možda")


def test_rezime_broji_neslaganja_po_klasi():
    redovi = ([{"oznaka": "varoa", "procjena": "varoa"}] * 90 + [{"oznaka": "varoa", "procjena": "bez_varoe"}] * 6
              + [{"oznaka": "varoa", "procjena": "nesigurno"}] * 4
              + [{"oznaka": "bez_varoe", "procjena": "bez_varoe"}] * 99
              + [{"oznaka": "bez_varoe", "procjena": "varoa"}])
    v, b = rezime(redovi)
    assert (v["pregledano"], v["slaze_se"], v["ne_slaze_se"], v["nesigurno"]) == (100, 90, 6, 4)
    assert v["udio_neslaganja"] == 0.06 and v["interval_od"] < 0.06 < v["interval_do"]
    assert (b["ne_slaze_se"], b["udio_neslaganja"]) == (1, 0.01)


def test_wilson():
    od, do = wilson(3, 100)
    assert od == pytest.approx(0.0103, abs=1e-3) and do == pytest.approx(0.0846, abs=1e-3)
    assert wilson(0, 100)[0] == 0.0 and wilson(0, 0) == (0.0, 1.0)


def test_ponovni_pregled_oznaci_ponovljene(tmp_path):
    fajl = tmp_path / "pregled.csv"
    u = uzorak(_podjela())[:3]
    for s, p in zip(u, ("varoa", "nesigurno", "bez_varoe")):
        upisi(fajl, s, p)
    ponovo = za_ponovni_pregled(fajl, u, [2])
    assert [s["redni"] for s in ponovo] == [2] and ponovo[0]["ponovljeno"] == "da"
    assert ponovo[0]["prvobitna_procjena"] == "nesigurno"
    assert preostale(u, fajl) == ponovo[:0] + [u[1]]           # odgovor za 2 je obrisan
    upisi(fajl, ponovo[0], "bez_varoe")
    r = {int(x["redni"]): x for x in ucitaj(fajl)}
    assert r[2]["procjena"] == "bez_varoe" and r[2]["ponovljeno"] == "da" and r[2]["prvobitna_procjena"] == "nesigurno"
    assert r[1]["ponovljeno"] == ""
    # drugi ponovni pregled iste slike čuva PRVOBITNU procjenu
    ponovo2 = za_ponovni_pregled(fajl, u, [2])
    assert ponovo2[0]["prvobitna_procjena"] == "nesigurno"
    with pytest.raises(ValueError):
        za_ponovni_pregled(fajl, u, [99])


def test_nazad_u_ponovnom_pregledu_ne_brise_druge_odgovore(tmp_path, monkeypatch):
    # "b" u ponovnom pregledu briše samo odgovor upravo pregledane slike, ne zadnji redni broj u fajlu
    import cv2
    import numpy as np
    from PIL import Image

    from varoa.podaci import provjera_oznaka as po

    podjela = []
    for k in ("varoa", "bez_varoe"):
        (tmp_path / "test" / k).mkdir(parents=True)
        for i in range(3):
            ime = f"{k[0]}{i}.png"
            Image.fromarray(np.full((40, 20, 3), 120, np.uint8)).save(tmp_path / "test" / k / ime)
            podjela.append({"ime": ime, "klasa": k, "dio": "test"})
    fajl = tmp_path / "p.csv"
    u = uzorak(podjela, po_klasi=3)
    for s in u:
        upisi(fajl, s, "nesigurno")
    tipke = iter([ord("v"), 13, ord("b"), ord("n"), 13, ord("d"), 13])   # 2: v, nazad, 2: n, 3: d
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a: next(tipke))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    po.pregledaj(za_ponovni_pregled(fajl, u, [2, 3]), tmp_path, fajl)
    r = {int(x["redni"]): x for x in ucitaj(fajl)}
    assert len(r) == 6                                       # ništa nije izgubljeno
    assert r[2]["procjena"] == "bez_varoe" and r[2]["ponovljeno"] == "da"
    assert r[3]["procjena"] == "nesigurno" and r[3]["ponovljeno"] == "da"
    assert r[6]["procjena"] == "nesigurno" and r[6]["ponovljeno"] == ""

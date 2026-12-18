"""Testovi pomoćnih funkcija za ručno označavanje (bez prozora)."""

from varoa.klasicno.oznacavanje import (
    PRESKOCENO, dodaj_oznake, iz_prikaza, kandidati, ponisti_zadnju, preostale, redoslijed,
    redovi_slike, stanje, ucitaj_oznake,
)

PODJELA = [
    {"ime": "a.jpeg", "klasa": "varoa", "dio": "train"},
    {"ime": "b.jpeg", "klasa": "varoa", "dio": "val"},
    {"ime": "c.jpeg", "klasa": "bez_varoe", "dio": "train"},
    {"ime": "d.jpeg", "klasa": "bez_varoe", "dio": "train"},
    {"ime": "e.jpeg", "klasa": "bez_varoe", "dio": "test"},
]
OZNAKE = {"c.jpeg": {"pollen": True}, "d.jpeg": {"pollen": False}, "e.jpeg": {"pollen": True}}


def test_kandidati_samo_train():
    k = kandidati(PODJELA, OZNAKE)
    assert k["varoa"] == ["a.jpeg"]
    assert k["polen"] == ["c.jpeg"]


def test_redoslijed_ponovljiv_i_ne_zavisi_od_ulaza():
    imena = [f"{i:03d}.jpeg" for i in range(50)]
    r = redoslijed(imena)
    assert r == redoslijed(list(reversed(imena)))
    assert sorted(r) == imena and r != imena


def test_redovi_slike_preskocena():
    redovi = redovi_slike("a.jpeg", "varoa", [])
    assert len(redovi) == 1 and redovi[0]["status"] == PRESKOCENO


def test_upis_stanje_i_preostale(tmp_path):
    fajl = tmp_path / "oznake.csv"
    imena = [f"{i:02d}.jpeg" for i in range(10)]
    poredak = redoslijed(imena)
    dodaj_oznake(fajl, redovi_slike(poredak[0], "varoa", [(1, 2, 3, 4), (5, 6, 7, 8)]))
    dodaj_oznake(fajl, redovi_slike(poredak[1], "varoa", []))
    redovi = ucitaj_oznake(fajl)
    assert len(redovi) == 3
    assert stanje(redovi, "varoa")[1:] == (1, 1)          # 1 označena slika, 1 preskočena
    assert stanje(redovi, "polen")[1:] == (0, 0)
    assert preostale(imena, redovi, "varoa", broj=3) == poredak[2:]
    assert preostale(imena, redovi, "varoa", broj=1) == []  # cilj dostignut


def test_ponisti_zadnju(tmp_path):
    fajl = tmp_path / "oznake.csv"
    dodaj_oznake(fajl, redovi_slike("a.jpeg", "varoa", [(1, 1, 2, 2)]))
    dodaj_oznake(fajl, redovi_slike("b.jpeg", "varoa", [(1, 1, 2, 2), (3, 3, 2, 2)]))
    assert ponisti_zadnju(fajl) == "b.jpeg"
    assert [r["ime"] for r in ucitaj_oznake(fajl)] == ["a.jpeg"]
    assert ponisti_zadnju(fajl) == "a.jpeg"
    assert ponisti_zadnju(fajl) is None


def test_iz_prikaza_vraca_piksele_originala():
    assert iz_prikaza([(30, 60, 15, 9)], 3, (300, 150)) == [(10, 20, 5, 3)]
    assert iz_prikaza([(420, 0, 60, 30)], 3, (300, 150)) == [(140, 0, 10, 10)]  # odsječeno na rub
    assert iz_prikaza([(0, 0, 1, 1)], 3, (300, 150)) == []                      # premalo

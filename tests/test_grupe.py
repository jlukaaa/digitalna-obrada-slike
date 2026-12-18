"""Testovi za grupe skoro istih slika (#76)."""

import numpy as np

from varoa.podaci.grupe import grupe_iz_parova, opis_grupa


def test_lanac_je_jedna_grupa():
    # 0 ~ 1 i 1 ~ 2 → 0, 1, 2 su jedna grupa iako 0 i 2 nisu par
    assert grupe_iz_parova(6, [(0, 1), (1, 2), (4, 5)]).tolist() == [0, 0, 0, 1, 2, 2]


def test_bez_parova_svaka_slika_svoja_grupa():
    assert grupe_iz_parova(4, []).tolist() == [0, 1, 2, 3]


def test_grupe_ne_zavise_od_redoslijeda_parova():
    parovi = [(3, 4), (0, 4), (6, 7), (2, 6)]
    assert grupe_iz_parova(8, parovi).tolist() == grupe_iz_parova(8, parovi[::-1]).tolist()


def test_parovi_kao_numpy_brojevi():
    i, j = np.array([0, 2]), np.array([1, 3])          # kao kolone iz parovi_iznad_praga
    assert grupe_iz_parova(4, zip(i, j)).tolist() == [0, 0, 1, 1]


def test_opis_grupa():
    g = grupe_iz_parova(6, [(0, 1), (1, 2), (4, 5)])
    opis = opis_grupa(g, ["varoa", "varoa", "bez_varoe", "varoa", "varoa", "varoa"])
    assert opis == {"grupa": 3, "grupa_sa_vise_slika": 2, "slika_u_grupama": 5,
                    "najveca_grupa": 3, "mjesovitih_grupa": 1}

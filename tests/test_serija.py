"""Prolaz kroz mnogo slika iz košnice (#105) – izbor slika i dopisivanje tabela (bez modela)."""

import cv2
import numpy as np
import pandas as pd

from varoa.kosnica.serija import dopisi, ime_foldera, snimi_sliku, spisak_slika


def prazni_fajlovi(folder, imena):
    folder.mkdir(parents=True, exist_ok=True)
    for ime in imena:
        (folder / ime).write_bytes(b"")


def test_spisak_svaka_k_ta_po_vremenu(tmp_path):
    imena = [f"slika_C_2026-08-01_07-30-{s:02d}-000.jpg" for s in range(10)]
    prazni_fajlovi(tmp_path / "Kosnica 1" / "Slike6", reversed(imena))      # redoslijed na disku nije bitan
    prazni_fajlovi(tmp_path / "Kosnica 1" / "Slike7", imena[:3])
    prazni_fajlovi(tmp_path / "Kosnica 1" / "Slike6", ["opis.txt", "bez_vremena.jpg"])   # nisu slike sa vremenom
    spisak = spisak_slika(tmp_path, korak=4)
    assert [f.name for f in spisak] == [imena[0], imena[4], imena[8], imena[0]]
    assert [f.parent.name for f in spisak] == ["Slike6", "Slike6", "Slike6", "Slike7"]


def test_dopisi_dodaje_bez_novog_zaglavlja(tmp_path):
    f = tmp_path / "t.csv"
    dopisi(f, [{"a": 1, "b": "č"}])
    dopisi(f, [])                                        # prazna lista se ne piše
    dopisi(f, [{"a": 2, "b": "x"}])
    assert pd.read_csv(f, encoding="utf-8-sig").to_dict("list") == {"a": [1, 2], "b": ["č", "x"]}


def test_ime_foldera_bez_kvacica_i_razmaka():
    assert ime_foldera("provjeri ručno") == "provjeri_rucno"
    assert ime_foldera("nema varoe") == "nema_varoe"


def test_snimi_sliku_sa_kvacicama_u_putanji(tmp_path):
    folder = tmp_path / "provjeri ručno"                 # č: cv2.imwrite na Windowsu ovdje šuti i ne snimi
    folder.mkdir()
    slika = np.random.default_rng(0).integers(0, 256, (30, 20, 3), dtype=np.uint8)
    snimi_sliku(folder / "p.png", slika)
    procitana = cv2.imdecode(np.fromfile(str(folder / "p.png"), np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(cv2.cvtColor(procitana, cv2.COLOR_BGR2RGB), slika)

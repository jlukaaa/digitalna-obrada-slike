import pytest

from varoa.konfiguracija import KORIJEN_REPOA, GreskaKonfiguracije, ucitaj_konfiguraciju


def _yaml(tmp_path, dataset):
    f = tmp_path / "config_lokalno.yaml"
    f.write_text(
        "putanje:\n"
        f"  dataset: '{dataset}'\n"
        f"  modeli: '{tmp_path / 'izlaz' / 'modeli'}'\n"
        f"  rezultati: '{tmp_path / 'izlaz' / 'rezultati'}'\n",
        encoding="utf-8",
    )
    return f


def test_korijen_repoa():
    assert (KORIJEN_REPOA / "pyproject.toml").is_file()


def test_nema_fajla(tmp_path):
    with pytest.raises(GreskaKonfiguracije, match="Nema lokalne konfiguracije"):
        ucitaj_konfiguraciju(fajl=tmp_path / "nema.yaml")


def test_nepostojeci_dataset(tmp_path):
    with pytest.raises(GreskaKonfiguracije, match="dataset ne postoji"):
        ucitaj_konfiguraciju(fajl=_yaml(tmp_path, tmp_path / "nema"))


def test_ispravna_konfiguracija_pravi_izlaze(tmp_path):
    (tmp_path / "dataset").mkdir()
    cfg = ucitaj_konfiguraciju(fajl=_yaml(tmp_path, tmp_path / "dataset"))
    for kljuc in ("modeli", "rezultati"):
        assert cfg["putanje"][kljuc].is_dir()

import pytest

from varoa.konfiguracija import KORIJEN_REPOA, GreskaKonfiguracije, ucitaj_konfiguraciju


def _yaml(tmp_path, izvor):
    f = tmp_path / "config_lokalno.yaml"
    f.write_text(
        "putanje:\n"
        f"  izvor: '{izvor}'\n"
        f"  dataset: '{tmp_path / 'izlaz' / 'dataset'}'\n"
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


def test_nepostojeci_izvor(tmp_path):
    with pytest.raises(GreskaKonfiguracije, match="izvor ne postoji"):
        ucitaj_konfiguraciju(fajl=_yaml(tmp_path, tmp_path / "nema"))


def test_ispravna_konfiguracija_pravi_izlaze(tmp_path):
    (tmp_path / "bee_dataset").mkdir()
    cfg = ucitaj_konfiguraciju(fajl=_yaml(tmp_path, tmp_path / "bee_dataset"))
    for kljuc in ("dataset", "modeli", "rezultati"):
        assert cfg["putanje"][kljuc].is_dir()

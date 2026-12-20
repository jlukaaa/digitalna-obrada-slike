"""Analiza jedne pčele za interfejs (#102)."""

import yaml

from varoa.fuzija import PRAG_KLASICNO
from varoa.predikcija import FAJL_FUZIJE


def test_fuzija_yaml_isti_prag_kao_fuzija():
    with open(FAJL_FUZIJE, encoding="utf-8") as f:
        p = yaml.safe_load(f)
    assert p["prag_klasicno"] == PRAG_KLASICNO
    assert p["prag_sigurnog_cnn"] is None

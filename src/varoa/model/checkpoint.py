"""Snimanje i učitavanje istreniranog modela.

Modeli se čuvaju u ``putanje.modeli`` (van repoa) – ``.pt`` fajlovi nikad ne idu u git.
"""

from __future__ import annotations

from pathlib import Path


def sacuvaj(model, putanja: Path, metapodaci: dict) -> None:
    """Snimi težine zajedno sa podacima potrebnim za predikciju
    (ime arhitekture, klase, veličina slike, konfiguracija treninga)."""
    raise NotImplementedError


def ucitaj(putanja: Path):
    """Učitaj model snimljen sa ``sacuvaj``; vrati ``(model, metapodaci)``."""
    raise NotImplementedError

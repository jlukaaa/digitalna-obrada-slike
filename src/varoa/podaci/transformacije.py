"""Transformacije slika prije ulaska u mrežu."""

from __future__ import annotations

VELICINA = 224      # ulaz mreže: VELICINA × VELICINA px


def za_trening(velicina: int = VELICINA):
    """Promjena veličine, augmentacija (okretanje, boja...) i normalizacija."""
    raise NotImplementedError


def za_evaluaciju(velicina: int = VELICINA):
    """Samo promjena veličine i normalizacija, bez nasumičnih izmjena.

    Ista transformacija se koristi u evaluaciji, predikciji i interfejsu.
    """
    raise NotImplementedError

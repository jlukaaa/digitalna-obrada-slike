"""Transformacije slika prije ulaska u mrežu."""

from __future__ import annotations
from PIL import Image, ImageOps

VELICINA = 224      # ulaz mreže: VELICINA × VELICINA px

SIVA = (128, 128, 128)

class DopuniDoKvadrata:
    """ Dopuni sliku do kvadrata sivom bojom, sa originalom u sredini"""

    def __init__(self, boja = SIVA):
        self.boja = boja

    def __call__(self, slika: Image.Image) -> Image.Image:
        sirina, visina = slika.size
        strana = max (sirina, visina)                    # 1) stranica kvadrata

        if sirina == visina:
            return slika

        lijevo = (strana - sirina) // 2
        desno = strana - sirina - lijevo
        gore = (strana - visina) // 2
        dolje = strana - visina - gore

        return ImageOps.expand(slika, border=(lijevo, gore, desno, dolje), fill=self.boja)

def za_trening(velicina: int = VELICINA):
    """Promjena veličine, augmentacija (okretanje, boja...) i normalizacija."""
    raise NotImplementedError


def za_evaluaciju(velicina: int = VELICINA):
    """Samo promjena veličine i normalizacija, bez nasumičnih izmjena.

    Ista transformacija se koristi u evaluaciji, predikciji i interfejsu.
    """
    raise NotImplementedError

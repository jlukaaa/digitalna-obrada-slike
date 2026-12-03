"""Transformacije slika prije ulaska u mrežu."""

from __future__ import annotations
from PIL import Image, ImageOps
from torchvision import transforms as T

VELICINA = 224  # ulaz mreže: VELICINA × VELICINA px

SIVA = (128, 128, 128)
SREDINA = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class DopuniDoKvadrata:
    """Dopuni sliku do kvadrata sivom bojom, sa originalom u sredini"""

    def __init__(self, boja=SIVA):
        self.boja = boja

    def __call__(self, slika: Image.Image) -> Image.Image:
        sirina, visina = slika.size
        strana = max(sirina, visina)  # 1) stranica kvadrata

        if sirina == visina:
            return slika

        lijevo = (strana - sirina) // 2
        desno = strana - sirina - lijevo
        gore = (strana - visina) // 2
        dolje = strana - visina - gore

        return ImageOps.expand(slika, border=(lijevo, gore, desno, dolje), fill=self.boja)


def za_trening(velicina: int = VELICINA):
    """Promjena veličine, augmentacija (okretanje, boja...) i normalizacija."""
    return T.Compose(
        [
            DopuniDoKvadrata(),
            T.Resize((velicina, velicina)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(15, fill=SIVA),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(SREDINA, STD),
        ]
    )


def za_evaluaciju(velicina: int = VELICINA):
    """Samo promjena veličine i normalizacija, bez nasumičnih izmjena.
    Ista transformacija se koristi u evaluaciji, predikciji i interfejsu.
    """
    return T.Compose(
        [
            DopuniDoKvadrata(),
            T.Resize((velicina, velicina)),
            T.ToTensor(),
            T.Normalize(SREDINA, STD),
        ]
    )

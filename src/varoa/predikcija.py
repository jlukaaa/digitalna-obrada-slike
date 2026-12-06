"""Predikcija za jednu sliku pčele.

Ovo je jedina veza između modela i interfejsa: interfejs poziva samo ``predvidi``.

Upotreba::

    python -m varoa.predikcija <slika.jpg> --model <putanja do .pt>
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Rezultat:
    klasa: str            # "varoa" ili "bez_varoe"
    vjerovatnoca: float   # vjerovatnoća klase "varoa", 0–1


def predvidi(slika, model) -> Rezultat:
    """Klasifikuj jednu sliku (putanja ili PIL slika) već učitanim modelom."""
    raise NotImplementedError


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("slika", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args(argv)
    raise NotImplementedError(f"Predikcija još nije implementirana ({args.slika}).")


if __name__ == "__main__":
    main()

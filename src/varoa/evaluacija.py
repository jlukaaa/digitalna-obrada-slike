"""Evaluacija istreniranog modela na test skupu.

Metrike (accuracy, precision, recall, F1, matrica konfuzije) idu u
``results/*.csv`` – samo brojevi, bez slika.

Upotreba::

    python -m varoa.evaluacija --model <putanja do .pt>
"""

from __future__ import annotations

import argparse
from pathlib import Path


def evaluiraj(putanja_modela: Path, dio: str = "test") -> dict:
    """Izračunaj metrike modela na jednom dijelu skupa."""
    raise NotImplementedError


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dio", default="test")
    args = parser.parse_args(argv)
    raise NotImplementedError(f"Evaluacija još nije implementirana ({args.model}).")


if __name__ == "__main__":
    main()

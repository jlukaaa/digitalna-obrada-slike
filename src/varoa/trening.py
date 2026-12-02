"""Treniranje klasifikatora.

Upotreba::

    python -m varoa.trening --config configs/trening.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path


def treniraj(postavke: dict) -> Path:
    """Istreniraj model po postavkama iz ``configs/trening.yaml``.

    Najbolji model (po rezultatu na ``val``) snima u ``putanje.modeli``
    i vraća putanju do njega.
    """
    raise NotImplementedError


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/trening.yaml"))
    args = parser.parse_args(argv)
    raise NotImplementedError(f"Trening još nije implementiran ({args.config}).")


if __name__ == "__main__":
    main()

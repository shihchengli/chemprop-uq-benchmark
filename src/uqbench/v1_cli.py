"""Chemprop's command line with the losses of :mod:`uqbench.v1` available."""

from chemprop.cli.main import main

from . import v1  # noqa: F401  (registers the loss)

if __name__ == "__main__":
    main()

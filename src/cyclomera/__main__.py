"""Allow invoking Cyclomera directly via ``python -m cyclomera``."""

from cyclomera.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

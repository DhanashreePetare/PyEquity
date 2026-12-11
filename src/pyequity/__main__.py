
"""Allow PyEquity to run using python -m pyequity."""

from pyequity.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())

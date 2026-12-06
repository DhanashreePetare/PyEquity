# PyEquity

Unified Python access to Indian market data, returned as clean pandas DataFrames.

PyEquity reads publicly available data from NSE, BSE, AMFI and SEBI-mandated
NSE disclosures and returns it in one consistent schema. Its aim is data you can
check: incomplete results are flagged with warnings, never passed off as
complete.

> **Research and education only.** PyEquity is not investment advice and not a
> real-time or guaranteed data service. Read [docs/disclaimer.md](docs/disclaimer.md)
> before relying on any output.

## Features

| Area | What you get | Source |
|---|---|---|
| Equity prices | Daily OHLCV for an NSE symbol, with automatic NSE-to-BSE fallback | NSE, BSE |
| Indices | Daily index history (connector level, see [docs/api.md](docs/api.md)) | NSE |
| Futures and options | Daily history per contract, list of live expiries | NSE |
| Corporate actions | Dividends, bonuses, splits, rights, with ratios parsed into columns | NSE |
| Price adjustment | Bonus and split adjustment of raw prices | computed locally |
| Mutual funds | NAV history for an AMFI scheme code, with AMFI official-file fallback | mfapi.in, AMFI |
| Bulk deals | Latest day complete; older days flagged when NSE truncates them | NSE |

Also built in: one schema per dataset ([data dictionary](docs/data-dictionary.md)),
integrity checks (`validate`), automatic splitting of long date ranges so
exchange row caps do not silently cut data, retries, and a local disk cache.

## Requirements

- Python 3.9 or newer (as declared in `pyproject.toml`)
- `pandas` and `requests` (installed automatically)
- Internet access. All data is fetched live from public servers.

The test suite was last run with Python 3.12 / pandas 3.0 and Python 3.13 /
pandas 2.3. Older pandas versions down to the declared `pandas>=1.5` have not
been tested.

## Installation

PyEquity is not published on PyPI yet. Install from source:

```
git clone https://github.com/DhanashreePetare/PyEquity.git
cd PyEquity
pip install -e .
```

Check it works (no internet needed):

```
pip install pytest
pytest
```

## Quick start

Every public function takes dates as `"YYYY-MM-DD"` strings (or `date` /
`datetime` objects).

```python
from pyequity.api import stocks, mutual_funds, sebi, fno, actions

# Daily equity history. NSE first, BSE only if NSE fails.
df = stocks.get_history("RELIANCE", "2026-09-15", "2026-09-23")
print(df[["date", "open", "high", "low", "close", "volume", "source"]])
print(df.attrs["source"], df.attrs["fallback_used"])

# Mutual fund NAV for an AMFI scheme code
nav = mutual_funds.get_nav(119551, "2026-09-15", "2026-09-23")

# Corporate actions with parsed ratios
acts = actions.get_actions("RELIANCE", "2024-01-01", "2024-12-31")

# Futures history, and the expiries that are currently listed
fut = fno.get_history("RELIANCE", "2026-08-26", "2026-09-25")
expiries = fno.list_expiries("RELIANCE")

# Bulk deals: no dates = complete list for the latest trading day
latest = sebi.get_bulk_deals()
```

### Adjusting prices for bonuses and splits

NSE prices are raw: a 1:1 bonus halves the price on the ex-date.
`stocks.get_history` returns raw prices. To adjust, pass raw prices and the
symbol's actions to `adjust_prices` once:

```python
from pyequity.api import stocks, actions
from pyequity.processing.adjust import adjust_prices

prices = stocks.get_history("RELIANCE", "2024-10-01", "2024-11-15", source="nse")
acts = actions.get_actions("RELIANCE", "2024-01-01", "2024-12-31")
adjusted = adjust_prices(prices, acts)
```

Only bonuses and splits are applied. Rights issues, demergers, mergers and
dividends are not adjusted, and the function warns when a price-affecting
action was skipped. See [docs/api.md](docs/api.md).

### Handling errors and warnings

The public API follows one policy:

- Bad arguments raise `InvalidArgumentError` (a `ValueError`).
- If no source could answer, `DataUnavailableError` is raised, because an
  empty result there would be mistaken for "no data".
- Data that is empty, incomplete or from a fallback source is returned **with a
  warning** that says what is wrong.

```python
import warnings
from pyequity.api import stocks
from pyequity.api._errors import (
    DataUnavailableError, InvalidArgumentError, IncompleteDataWarning)

try:
    with warnings.catch_warnings():
        warnings.simplefilter("error", IncompleteDataWarning)  # make it strict
        df = stocks.get_history("RELIANCE", "2026-09-01", "2026-09-30")
except InvalidArgumentError as exc:
    print("bad input:", exc)
except DataUnavailableError as exc:
    print("no source answered:", exc)
```

Lower-level functions in `pyequity.connectors` never raise on normal failures.
They log the problem and return an empty frame. The library is silent unless
you enable logging:

```python
import logging
logging.basicConfig(level=logging.INFO)
```

## Cache

Equity, F&O and corporate-action requests use a local SQLite cache so repeated
or overlapping requests fetch only the missing dates. Only raw, complete,
non-empty, settled data is stored (today is never stored). Set
`PYEQUITY_CACHE=off` to disable it, or `PYEQUITY_CACHE_DIR` to choose the
folder. Details in [docs/api.md](docs/api.md).

## Documentation

- [API reference](docs/api.md): functions, parameters, return values, exceptions, warnings
- [Data dictionary](docs/data-dictionary.md): every dataset, column and type
- [Disclaimer and limitations](docs/disclaimer.md)
- [Contributing](CONTRIBUTING.md)
- Research notes: [docs/research/step1-findings.md](docs/research/step1-findings.md), [docs/design/fallback.md](docs/design/fallback.md)

## Project status

Version 0.1.0, pre-release. Not yet on PyPI. Public endpoints of NSE, BSE and
AMFI can change without notice; `python tools/health_check.py` checks the
endpoints PyEquity uses.

## License

No license file is present in the repository yet. Add one before publishing.
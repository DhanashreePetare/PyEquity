# PyEquity

**Unified Python access to Indian financial market data.**

PyEquity is a Python library that provides unified, validated access to publicly available Indian financial market data from the National Stock Exchange (NSE), Bombay Stock Exchange (BSE), Association of Mutual Funds in India (AMFI), and SEBI-mandated disclosures published through NSE.

It provides a consistent interface and structured pandas DataFrames across multiple data sources, with built-in validation, reliability mechanisms, caching, and fallback handling.

PyEquity is intended for research, education, and data analysis. It does not provide investment advice or trading recommendations.

---

## Features

| Feature | Description |
|---|---|
| **Equity Market Data** | Historical equity prices from NSE, with BSE fallback support. |
| **Index Data** | Historical data for NSE indices, including NIFTY 50. |
| **Futures & Options** | Historical futures and options data, along with available expiry dates. |
| **Corporate Actions** | Corporate action information, including dividends, bonuses, splits, rights issues, and other announcements. |
| **Price Adjustments** | Adjusts historical equity prices for bonus issues and stock splits. |
| **Mutual Fund NAV** | Historical NAV data using mfapi.in, with AMFI official data fallback. |
| **Bulk Deals** | Bulk deal disclosures published through NSE. |

### Built-in capabilities

- **Unified Data Schema:** Consistent column structures and data types across datasets.
- **Data Validation:** Schema enforcement, integrity checks, and data-quality warnings.
- **Automatic Range Splitting:** Handles long historical requests to reduce data loss from source-imposed row limits.
- **Fallback Mechanisms:** Uses alternative data sources when supported primary sources fail.
- **Retry Handling:** Provides retry mechanisms for transient request failures.
- **Local Caching:** SQLite-based caching to reduce repeated network requests.
- **Logging and Warnings:** Makes fallback usage, incomplete results, and data-quality issues visible.

---

## Requirements

- Python 3.9 or later
- pandas 2.0 or later
- requests
- Internet connectivity for retrieving live data

**Tested environment:** Python 3.13.2 with pandas 2.3.2.

Other supported dependency combinations should be validated in their respective environments.

---

## Installation

### Install from PyPI

Once the package is published:

```bash
pip install pyequity-toolkit
```

### Install from source

```bash
git clone https://github.com/PyEquity/PyEquity.git

cd PyEquity

pip install .
```

For development and testing:

```bash
pip install -e .
pip install pytest
pytest
```


## Command-Line Interface

PyEquity provides a command-line interface for downloading,
exporting and analyzing historical stock market data.

### Installation

Install PyEquity with optional Excel and chart support:

```bash
pip install -e ".[excel,charts]"
```

### 1. Download Stock Data

Download historical data for one company:

```bash
pyequity download RELIANCE \
    --start 2025-01-01 \
    --end 2025-12-31
```

Download multiple companies:

```bash
pyequity download RELIANCE TCS INFY HDFCBANK \
    --start 2025-01-01 \
    --end 2025-12-31
```

Data is saved as individual CSV files in the `data/` directory.

### 2. Export Data

Export downloaded data to JSON:

```bash
pyequity export data/RELIANCE.csv --format json
```

Export to Excel:

```bash
pyequity export data/RELIANCE.csv --format excel
```

Supported formats:
- CSV
- JSON
- Excel

### 3. Analyze Stock Data

Generate a statistical summary:

```bash
pyequity analyze data/RELIANCE.csv
```

Generate a statistical summary and closing-price chart:

```bash
pyequity analyze data/RELIANCE.csv --plot
```

The chart is saved as a PNG image.

Users can also specify a custom chart location:

```bash
pyequity analyze data/RELIANCE.csv \
    --plot reports/reliance.png
```

The analysis includes:
- Average closing price
- Highest and lowest closing prices
- First and last closing prices
- Absolute price change
- Overall percentage change
- Average daily return

---

## Quick Start

PyEquity provides separate modules for accessing different datasets.

### 1. Equity Historical Data

```python
from pyequity.api import stocks

df = stocks.get_history(
    "RELIANCE",
    "2026-09-15",
    "2026-09-23"
)

print(df.head())
```

By default, PyEquity attempts to retrieve data from NSE and uses BSE as a fallback if the NSE request fails.

You can also explicitly select a source:

```python
df = stocks.get_history(
    "RELIANCE",
    "2026-09-15",
    "2026-09-23",
    source="nse"
)
```

### 2. Mutual Fund NAV Data

```python
from pyequity.api import mutual_funds

nav = mutual_funds.get_nav(
    119551,
    "2026-09-15",
    "2026-09-23"
)

print(nav.head())
```

The default source uses mfapi.in, with AMFI official files as a fallback when the primary source fails.

### 3. Corporate Actions

```python
from pyequity.api import actions

df = actions.get_actions(
    "RELIANCE",
    "2020-01-01",
    "2026-06-30"
)

print(df.head())
```

### 4. Futures and Options

```python
from pyequity.api import fno

futures = fno.get_history(
    "RELIANCE",
    "2026-08-26",
    "2026-09-25"
)

print(futures.head())
```

To retrieve currently listed expiry dates:

```python
expiries = fno.list_expiries("RELIANCE")

print(expiries)
```

### 5. Bulk Deals

```python
from pyequity.api import sebi

deals = sebi.get_bulk_deals()

print(deals.head())
```

For historical data within a specified date range:

```python
deals = sebi.get_bulk_deals(
    "2026-09-14",
    "2026-09-18"
)
```

---

## Price Adjustments

PyEquity supports historical price adjustments for bonus issues and stock splits.

The adjustment functionality is available through `pyequity.processing.adjust`.

```python
from pyequity.api import stocks, actions
from pyequity.processing.adjust import adjust_prices

prices = stocks.get_history(
    "RELIANCE",
    "2020-01-01",
    "2026-06-30"
)

corporate_actions = actions.get_actions(
    "RELIANCE",
    "2020-01-01",
    "2026-06-30"
)

adjusted_prices = adjust_prices(
    prices,
    corporate_actions
)

print(adjusted_prices.head())
```

**Important:** Adjustments currently cover bonus issues and stock splits. Other price-affecting corporate actions may be skipped with warnings. Always use raw prices as input and avoid adjusting the same data more than once.

---

## Error Handling and Data Quality

PyEquity distinguishes between invalid inputs, unavailable data, empty results, fallback usage, and incomplete datasets.

The public API provides:

- `InvalidArgumentError`
- `DataUnavailableError`
- `EmptyResultWarning`
- `FallbackWarning`
- `IncompleteDataWarning`
- `DataQualityWarning`

Warnings and metadata help users identify when a result is incomplete or has been retrieved through a fallback source.

For stricter handling, Python warnings can be configured as errors:

```python
import warnings

from pyequity.api._errors import PyEquityWarning

warnings.simplefilter("error", PyEquityWarning)
```

---

## Caching

PyEquity uses a local SQLite cache for selected datasets:

- Equity historical data
- Futures and options historical data
- Corporate actions

The cache stores eligible raw data and avoids unnecessary repeated requests.

Caching can be disabled using:

```bash
PYEQUITY_CACHE=off
```

The cache directory can be configured through:

```bash
PYEQUITY_CACHE_DIR=/path/to/cache
```

Cache behavior and configuration are described in the API documentation.

---

## Documentation

For detailed technical information, refer to:

- [API Reference](https://github.com/PyEquity/PyEquity/blob/main/docs/api.md)
- [Data Dictionary](https://github.com/PyEquity/PyEquity/blob/main/docs/data-dictionary.md)
- [Disclaimer and Limitations](https://github.com/PyEquity/PyEquity/blob/main/docs/disclaimer.md)

---

## Project Status

**Version:** `0.1.0`

PyEquity is preparing its initial public release.

The project is under active development. Public data endpoints may change, and data availability and completeness depend on the respective source providers.

For endpoint availability checks, run:

```bash
python tools/health_check.py
```

---

## Disclaimer

PyEquity is intended for research, educational, and analytical purposes only.

It does not provide investment advice, trading signals, forecasts, or order placement.

The library retrieves publicly available information from external data sources. Data may be delayed, incomplete, inaccurate, or unavailable. Users should independently verify information against official sources before relying on it.

PyEquity should not be used as the sole basis for financial or investment decisions, or for real-time and latency-sensitive applications.

Please read the [full disclaimer](https://github.com/PyEquity/PyEquity/blob/main/docs/disclaimer.md) before using the library.

---

## License and Usage

PyEquity is distributed under a **proprietary, all-rights-reserved model** and is not an open-source project.

The project maintainers intend to permit users to install and use the published package, while retaining control over modification, redistribution, sublicensing, and other reuse of the software.

The precise permissions and restrictions are governed by the project's proprietary usage terms. No rights beyond those expressly granted by the applicable terms should be assumed.

For licensing and permissions enquiries, contact the project maintainers.

---

**PyEquity — Structured access to Indian market data.**
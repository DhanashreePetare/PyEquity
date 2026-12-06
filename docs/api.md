# API reference

Everything here is implemented in the repository. Import the public modules
from `pyequity.api`:

```python
from pyequity.api import stocks, mutual_funds, sebi, fno, actions
```

Note: `from pyequity.api import get_history` gives `stocks.get_history`. `fno`
also has a `get_history`, so import the modules, not the bare function.

Contents: [Conventions](#conventions) · [stocks](#stocks) · [fno](#fno) ·
[actions](#actions) · [mutual_funds](#mutual_funds) · [sebi](#sebi) ·
[Adjusting prices](#adjusting-prices) · [Indices](#indices) ·
[Validation](#validation-and-normalisation) · [Cache](#cache) ·
[Exceptions and warnings](#exceptions-and-warnings)

## Conventions

- **Dates:** `"YYYY-MM-DD"` strings, `datetime.date`, `datetime` or pandas
  `Timestamp`. Other string formats raise `InvalidArgumentError`.
- **Symbols:** NSE trading symbols such as `"RELIANCE"`, case-insensitive.
- **Return type:** a pandas DataFrame in the standard schema for the dataset
  (see the [data dictionary](data-dictionary.md)), sorted oldest to newest.
  Metadata is in `df.attrs`. pandas can drop `attrs` after later operations
  (copying, merging), so read it straight after the call.
- **Errors:** see [Exceptions and warnings](#exceptions-and-warnings).
- **Logging:** silent by default. Enable with `logging.basicConfig(level=logging.INFO)`.

## stocks

### `stocks.get_history(symbol, start, end, *, source="auto", series="EQ")`

Daily equity history from NSE, BSE, or NSE with BSE fallback.

| Parameter | Type | Description |
|---|---|---|
| `symbol` | `str` | NSE symbol, e.g. `"RELIANCE"` |
| `start`, `end` | date-like | Inclusive range; `start` may not be after `end` |
| `source` | `str` | `"auto"` (NSE first, BSE only if NSE *fails*), `"nse"` or `"bse"` |
| `series` | `str` | NSE series, default `"EQ"`. Used for NSE only |

**Returns** a DataFrame with the `equity` schema (`date, open, high, low,
close, volume, trades, symbol, source`). Prices are raw (not adjusted).
`df.attrs`: `source` (`"NSE"` or `"BSE"`), `fallback_used` (bool),
`fallback_reason` (str).

**Raises**
- `InvalidArgumentError`: empty symbol, bad dates or range, `source` not one of the three, empty `series`.
- `DataUnavailableError`: the data could not be fetched (both sources failed in `"auto"`), the response was invalid, or it did not match the schema.

**Warns**
- `EmptyResultWarning`: the source answered with no rows. An empty answer does not trigger fallback.
- `FallbackWarning`: BSE supplied the data because NSE failed.
- `DataQualityWarning`: the result failed integrity checks (see [validation](#validation-and-normalisation)).

Notes: BSE needs a scripcode from the built-in symbol map (2,280 symbols); a
symbol without one cannot be fetched from BSE. NSE and BSE volumes and closes
differ, so a result never mixes the two.

```python
df = stocks.get_history("RELIANCE", "2026-09-15", "2026-09-23", source="nse")
```

## fno

### `fno.get_history(symbol, start, end, *, instrument="FUTSTK", expiry=None, strike=None, option_type=None)`

Daily futures or options history for one underlying, from NSE.

| Parameter | Type | Description |
|---|---|---|
| `symbol` | `str` | Underlying, e.g. `"RELIANCE"`, `"BANKNIFTY"` |
| `start`, `end` | date-like | Inclusive range |
| `instrument` | `str` | `"FUTSTK"` (default), `"OPTSTK"`, `"FUTIDX"`, `"OPTIDX"` |
| `expiry` | `str`/date/None | `YYYY-MM-DD` or NSE style `27-Oct-2026`. Past expiries allowed. `None` returns every contract listed on each day |
| `strike` | `float`/None | Positive number. **Required for options**, not allowed for futures |
| `option_type` | `str`/None | `"CE"` or `"PE"`. **Required for options**, not allowed for futures |

**Returns** a DataFrame with the `fno` schema, `source` = `"NSE_FO"`.
`df.attrs`: `source`, `failed_ranges` (list of `"start..end"` strings).

**Raises**
- `InvalidArgumentError`: bad symbol, instrument, dates, expiry, strike or option type; options without both `strike` and `option_type`; futures with either.
- `DataUnavailableError`: NSE could not answer at all.

**Warns** `EmptyResultWarning` (no rows), `IncompleteDataWarning` (some date
ranges failed, others returned data), `DataQualityWarning`.

```python
fut = fno.get_history("RELIANCE", "2026-08-26", "2026-09-25", expiry="2026-10-27")
opt = fno.get_history("RELIANCE", "2026-01-01", "2026-01-31", instrument="OPTSTK",
                      expiry="2026-01-27", strike=1250, option_type="CE")
```

### `fno.list_expiries(symbol)`

Currently listed expiry dates for an underlying (live contracts only; not
cached). **Returns** a sorted `list[str]` of `YYYY-MM-DD`. An empty list means
NSE lists none (this is also what NSE says for an unknown symbol), with an
`EmptyResultWarning`. **Raises** `InvalidArgumentError` (bad symbol),
`DataUnavailableError` (NSE could not answer).

## actions

### `actions.get_actions(symbol, start=None, end=None)`

Corporate actions for one NSE symbol, filtered by **ex-date**.

| `start` / `end` | Result |
|---|---|
| neither | full available history plus announced upcoming actions (up to a year ahead) |
| `start` only | from `start` up to a year ahead |
| `end` only | from the earliest available history to `end` |
| both | exactly that range |

**Returns** a DataFrame with the `corporate_actions` schema, oldest first.
Prices are never adjusted here. `parse_status == "needs_review"` marks
demergers, mergers, schemes and text that did not parse cleanly: do not adjust
prices from those rows. `df.attrs`: `source`, `failed_ranges`.

**Raises** `InvalidArgumentError` (bad symbol/dates, reversed range, or a
one-sided date that contradicts the default bound), `DataUnavailableError`.

**Warns** `EmptyResultWarning` (NSE answers an unknown or renamed symbol exactly
like one with no actions, so empty does not prove the symbol is invalid),
`IncompleteDataWarning`, `DataQualityWarning`.

```python
acts = actions.get_actions("RELIANCE", "2020-01-01", "2026-06-30")
```

## mutual_funds

### `mutual_funds.get_nav(scheme_code, start, end, *, source="auto")`

NAV history for one scheme.

| Parameter | Type | Description |
|---|---|---|
| `scheme_code` | `int`/`str` | Positive AMFI scheme code, e.g. `119551` (digit strings accepted) |
| `start`, `end` | date-like | Inclusive range |
| `source` | `str` | `"auto"`: mfapi.in, then AMFI's official files only if mfapi.in *failed*. `"mfapi"`: never fall back. `"official"`: AMFI files only (slow: about 1 MB per day requested) |

**Returns** a DataFrame with the `nav` schema (`date, scheme_code,
scheme_name, nav, source`). `source` is `"AMFI"` for mfapi.in rows and
`"AMFI_OFFICIAL"` for AMFI file rows. `df.attrs`: `source`,
`requested_source`, `fallback_used`, `failed_chunks`.

**Raises** `InvalidArgumentError` (bad code, dates, range or `source`),
`DataUnavailableError` (no source could answer). An unknown scheme code is not
retried elsewhere; it returns an empty frame with a warning.

**Warns** `EmptyResultWarning`, `FallbackWarning`, `IncompleteDataWarning`
(some AMFI file ranges unreadable), `DataQualityWarning`.

```python
nav = mutual_funds.get_nav(119551, "2026-09-15", "2026-09-23")
```

## sebi

### `sebi.get_bulk_deals(start=None, end=None, *, complete_latest=True)`

Bulk deals disclosed on NSE (SEBI-mandated).

- **No dates:** the complete list for the latest trading day, from NSE's
  `bulk.csv` (`source` = `"SEBI_NSE_CSV"`).
- **With `start` and `end`:** one request per weekday. NSE returns at most 70
  rows per request, so busy days are truncated. Each such day is listed in an
  `IncompleteDataWarning` and in `df.attrs["capped_days"]`. If the latest
  trading day was capped and `complete_latest` is true, it is replaced by the
  complete list. Older capped days cannot be completed.

| Parameter | Type | Description |
|---|---|---|
| `start`, `end` | date-like/None | Give both or neither. Maximum range 366 days |
| `complete_latest` | `bool` | Replace a capped latest trading day with the complete file (one extra request, made only when needed) |

**Returns** a DataFrame with the `bulk_deals` schema. `df.attrs`:
`capped_days`, `failed_days`.

**Raises** `InvalidArgumentError` (only one of `start`/`end`, bad dates,
reversed range, range over 366 days), `DataUnavailableError` (nothing could be
fetched and some days failed).

**Warns** `EmptyResultWarning`, `IncompleteDataWarning` (capped or failed days).

```python
latest = sebi.get_bulk_deals()
week = sebi.get_bulk_deals("2026-09-14", "2026-09-18")
print(week.attrs["capped_days"])   # days that are incomplete
```

## Adjusting prices

`pyequity.processing.adjust` is not wrapped in `pyequity.api`; call it
directly. `stocks.get_history` has no `adjusted` argument.

### `adjust_prices(prices, actions)`

Adjusts **raw** equity prices for **bonus issues and splits**. Pass raw prices
exactly once; adjusting twice double-adjusts.

- `prices`: an `equity` frame (needs `date, open, high, low, close, volume,
  symbol`). May hold several symbols.
- `actions`: a `corporate_actions` frame (from `actions.get_actions`),
  matched per symbol, ignoring case.

**Returns** a new frame with the same index, row order and columns. OHLC are
multiplied by the cumulative factor (unrounded); volume is divided by it and
rounded; rows on or after the last applied ex-date are unchanged. If `actions`
is empty the prices come back unchanged. If a required column is missing it logs
an error and returns an empty equity frame.

**Raises** `TypeError` if an argument is not a DataFrame.

**Warns** `IncompleteDataWarning` (a price-affecting action in the range was
skipped: rights, demerger, merger, scheme, `needs_review`, unparseable ratio),
`DataQualityWarning` (adjusted previous close vs ex-date close outside 0.7 to
1.4; suggests already-adjusted prices or a wrong ratio). Warnings never change
the prices.

### `compute_factors(actions)`

One row per price-relevant ex-date for **one** symbol: `ex_date, factor, applied,
reason`. `factor` multiplies prices before the ex-date. Raises `TypeError` (not
a DataFrame) or `ValueError` (missing parsed columns, or more than one symbol).

## Indices

There is no `pyequity.api` module for indices yet. Use the connector:

```python
from pyequity.connectors.indices import fetch_index_history, list_indices

df = fetch_index_history("NIFTY 50", "2026-09-15", "2026-09-23")
names = list_indices()
```

`fetch_index_history(index_name, from_date, to_date)` takes `YYYY-MM-DD`
dates and returns the `index` schema. As a connector it **never raises**: bad
input or any failure (including a chunk that fails or a single day at NSE's
row cap) returns an empty frame and logs the reason, so an empty frame does not
by itself tell you why. `list_indices()` returns NSE's current index names, or
`[]` if NSE could not be reached; being listed does not guarantee history.

## Validation and normalisation

`pyequity.processing.normalize` is used inside the public API and is also
available directly.

- `normalize(df, dataset, *, source=None)`: enforces schema columns and dtypes,
  stable sort by date, drops duplicates on the dataset key, resets the index.
  Never drops rows because values look wrong. Missing integer values become 0
  with a logged warning (missing is not the same as zero). Raises `ValueError`
  for an unknown dataset, `TypeError` for a non-DataFrame; returns an empty
  frame if a required schema column is missing.
- `validate(df, dataset, *, start=None, end=None, max_gap_days=5, edge_tolerance_days=7)`:
  returns a `ValidationReport` (`.ok`, `.errors`, `.warnings`, `.has(code)`,
  `.summary()`); never modifies the data. Errors include `missing_columns`,
  `bad_dtype`, `null_prices`, `duplicate_keys`, `high_lt_low`,
  `negative_values`, `rows_outside_range`. Warnings include
  `close_outside_range`, `date_gaps`, `coverage_start`, `coverage_end`,
  `unsorted_dates`, `null_values`. Gap and coverage checks are heuristics (no
  holiday calendar).

Dataset names: `equity`, `index`, `fno`, `corporate_actions`, `nav`,
`bulk_deals`.

## Cache

`stocks.get_history`, `fno.get_history` and `actions.get_actions` use a shared
SQLite cache (`pyequity.reliability.cache`). `mutual_funds`, `sebi` and
`fno.list_expiries` are not cached.

- Raw data only; adjusted prices are never stored.
- Only complete, non-empty, settled data is stored. Today is never stored;
  empty or failed fetches are never stored, so they are asked again.
- Range-aware: an overlapping request fetches only the missing dates.
- Expiry: data older than 7 days stays valid 30 days; data from the last 7 days
  stays valid 1 hour. Open-ended corporate-action requests are stored as
  snapshots for 24 hours.
- `PYEQUITY_CACHE=off` (also `0`, `false`, `no`) disables it.
  `PYEQUITY_CACHE_DIR` sets the folder. Default: `%LOCALAPPDATA%\pyequity\cache`
  (Windows), `~/Library/Caches/pyequity` (macOS), `~/.cache/pyequity` (Linux).
- Clear it: `from pyequity.reliability.cache import get_default_cache;
  get_default_cache().clear()`. A cache problem never breaks a request; it falls
  back to fetching.

## Exceptions and warnings

All live in `pyequity.api._errors`.

| Class | Base | Meaning |
|---|---|---|
| `PyEquityError` | `Exception` | Base for exceptions from the public API |
| `InvalidArgumentError` | `PyEquityError`, `ValueError` | Malformed argument |
| `DataUnavailableError` | `PyEquityError` | No source could answer, so it is unknown whether data exists |
| `PyEquityWarning` | `UserWarning` | Base for warnings |
| `FallbackWarning` | `PyEquityWarning` | Data came from a fallback source |
| `IncompleteDataWarning` | `PyEquityWarning` | Rows known to be missing, or an action was not applied |
| `EmptyResultWarning` | `PyEquityWarning` | The source answered with no rows |
| `DataQualityWarning` | `PyEquityWarning` | The data failed integrity checks |

Policy: connectors never raise on normal failures (log and return an empty
frame); the public API raises for bad arguments or when nothing could answer,
and warns for everything else.

Treat warnings as errors when you need strictness:

```python
import warnings
from pyequity.api._errors import PyEquityWarning
warnings.simplefilter("error", PyEquityWarning)
```
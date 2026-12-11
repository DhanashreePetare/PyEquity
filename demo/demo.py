"""
PyEquity complete demo
Install: python -m pip install pyequity-toolkit
Run:     python pyequity_demo.py

Edit the DEMO SETTINGS below when asked for different data.
Live requests depend on NSE/BSE/AMFI endpoint availability.
"""

from datetime import date, timedelta
import logging
import warnings
import pandas as pd

from pyequity.api import stocks, mutual_funds, sebi, fno, actions
from pyequity.api._errors import PyEquityWarning
from pyequity.connectors.indices import fetch_index_history, list_indices
from pyequity.processing.normalize import validate
from pyequity.processing.adjust import adjust_prices
from pyequity.reliability.cache import get_default_cache


# ============================================================
# DEMO SETTINGS — change these values for the examiner's request
# ============================================================

SYMBOL = "RELIANCE"                 # TCS, INFY, HDFCBANK, ITC, etc.
START = (date.today() - timedelta(days=30)).isoformat()
END = (date.today() - timedelta(days=1)).isoformat()

INDEX_NAME = "NIFTY 50"
AMFI_SCHEME_CODE = 119551            # Replace with the required scheme code

FNO_INSTRUMENT = "FUTSTK"           # FUTSTK / OPTSTK / FUTIDX / OPTIDX
FNO_EXPIRY = None                   # Example: "2026-12-29"; None = all expiries
FNO_STRIKE = None                   # Required for options
FNO_OPTION_TYPE = None              # Required for options: "CE" or "PE"

HISTORICAL_BULK_DEALS = False       # False = latest day; True = date-range history

# Optional: turn on only after selecting a valid option expiry and strike.
RUN_OPTIONS_EXAMPLE = False
OPTIONS_EXPIRY = "2026-12-29"
OPTIONS_STRIKE = 1400
OPTIONS_TYPE = "CE"


# ============================================================
# Helpers
# ============================================================
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
warnings.simplefilter("default", PyEquityWarning)


def section(title):
    print("\n" + "=" * 68 + f"\n{title}\n" + "=" * 68)


def preview(label, df, rows=5):
    print(f"\n{label}")
    if not isinstance(df, pd.DataFrame):
        print(df)
        return
    print(f"Rows: {len(df)} | Columns: {list(df.columns)}")
    print(df.head(rows).to_string(index=False) if not df.empty else "No rows returned.")
    if df.attrs:
        print("Metadata:", df.attrs)


def run(title, fn):
    """Continue the demo if one live data source is unavailable."""
    section(title)
    try:
        return fn()
    except Exception as exc:
        print(f"Could not complete this section: {type(exc).__name__}: {exc}")
        return None


# ============================================================
# SIX DATA CONNECTORS
# ============================================================

# 1. EQUITY — NSE first; BSE is tried only if NSE fails.
equity = run("1. EQUITY HISTORY (NSE / BSE)", lambda: stocks.get_history(
    SYMBOL, START, END, source="auto"
))
if equity is not None:
    preview("Equity prices", equity)


# 2. INDEX — direct connector; a public api wrapper is not yet provided.
def get_index():
    print("Available index names:", list_indices()[:10])
    df = fetch_index_history(INDEX_NAME, START, END)
    preview("Index history", df)
    return df

index_data = run("2. NSE INDEX HISTORY", get_index)


# 3. FUTURES & OPTIONS — futures by default; options need expiry, strike and CE/PE.
def get_fno():
    df = fno.get_history(
        SYMBOL, START, END,
        instrument=FNO_INSTRUMENT, expiry=FNO_EXPIRY,
        strike=FNO_STRIKE, option_type=FNO_OPTION_TYPE,
    )
    preview("F&O history", df)
    print("Currently listed expiries:", fno.list_expiries(SYMBOL))
    return df

fno_data = run("3. FUTURES & OPTIONS", get_fno)

# Optional options example. Set RUN_OPTIONS_EXAMPLE=True and edit the 3 values above.
if RUN_OPTIONS_EXAMPLE:
    options = run("3A. OPTIONS CONTRACT", lambda: fno.get_history(
        SYMBOL, START, END, instrument="OPTSTK",
        expiry=OPTIONS_EXPIRY, strike=OPTIONS_STRIKE, option_type=OPTIONS_TYPE,
    ))
    if options is not None:
        preview("Options history", options)


# 4. CORPORATE ACTIONS — announcements; this call does not adjust prices.
corporate_actions = run("4. CORPORATE ACTIONS", lambda: actions.get_actions(
    SYMBOL, START, END
))
if corporate_actions is not None:
    preview("Corporate actions", corporate_actions)


# 5. MUTUAL FUND NAV — mfapi.in primary; official AMFI only if primary fails.
nav = run("5. MUTUAL FUND NAV (MFAPI / AMFI)", lambda: mutual_funds.get_nav(
    AMFI_SCHEME_CODE, START, END, source="auto"
))
if nav is not None:
    preview("NAV history", nav)


# 6. BULK DEALS — SEBI-mandated disclosures published through NSE.
def get_bulk_deals():
    if HISTORICAL_BULK_DEALS:
        df = sebi.get_bulk_deals(START, END, complete_latest=True)
    else:
        df = sebi.get_bulk_deals()       # Complete latest trading-day CSV
    preview("Bulk deals", df)
    print("Capped dates:", df.attrs.get("capped_days", []))
    print("Failed dates:", df.attrs.get("failed_days", []))
    return df

bulk_deals = run("6. BULK DEAL DISCLOSURES (SEBI / NSE)", get_bulk_deals)


# ============================================================
# ADDITIONAL / CROSS-CUTTING FEATURES
# ============================================================

# 7. PRICE ADJUSTMENT — raw prices + actions; bonus and splits only.
#    Apply once only. Reapplying adjust_prices() double-adjusts the series.
def price_adjustment():
    if equity is None or equity.empty or corporate_actions is None:
        print("Skipped: raw prices or corporate actions are unavailable.")
        return
    adjusted = adjust_prices(equity.copy(), corporate_actions.copy())
    preview("Adjusted prices", adjusted)
    return adjusted

adjusted_equity = run("7. CORPORATE-ACTION PRICE ADJUSTMENT", price_adjustment)


# 8. VALIDATION — reports data issues; it does not modify the DataFrame.
def validation_demo():
    datasets = [
        ("Equity", equity, "equity"), ("Index", index_data, "index"),
        ("F&O", fno_data, "fno"), ("Corporate actions", corporate_actions, "corporate_actions"),
        ("NAV", nav, "nav"), ("Bulk deals", bulk_deals, "bulk_deals"),
    ]
    for name, df, dataset in datasets:
        if isinstance(df, pd.DataFrame) and not df.empty:
            report = validate(df, dataset, start=START, end=END)
            print(f"{name}: {report.summary()}")
            for issue in report.issues[:3]:
                print(f"  {issue.severity.upper()} [{issue.code}]: {issue.message}")
        else:
            print(f"{name}: skipped (empty or unavailable).")

run("8. DATA VALIDATION", validation_demo)


# 9. SQLITE CACHE — equity, F&O and corporate actions are cache-enabled.
#    Repeating the same settled request demonstrates cache reuse.
def cache_demo():
    cache = get_default_cache()
    print("Cache stats before repeat:", cache.stats())
    if isinstance(equity, pd.DataFrame) and not equity.empty:
        again = stocks.get_history(SYMBOL, START, END, source="auto")
        print(f"Repeated equity request: {len(again)} rows.")
        print("Request metadata:", again.attrs)
    print("Cache stats after repeat:", cache.stats())

run("9. SQLITE CACHE", cache_demo)


# 10. FALLBACK / COMPLETENESS — show what actually happened; never force a fallback.
def source_summary():
    for name, df in [("Equity", equity), ("NAV", nav)]:
        if isinstance(df, pd.DataFrame):
            print(name, "| source:", df.attrs.get("source"),
                  "| fallback used:", df.attrs.get("fallback_used", False))
    if isinstance(nav, pd.DataFrame):
        print("AMFI failed chunks:", nav.attrs.get("failed_chunks", []))
    if isinstance(bulk_deals, pd.DataFrame):
        print("Bulk-deal capped dates:", bulk_deals.attrs.get("capped_days", []))
        print("Bulk-deal failed dates:", bulk_deals.attrs.get("failed_days", []))

run("10. FALLBACK & COMPLETENESS METADATA", source_summary)

section("DEMO COMPLETE")
print("For an examiner's live request, edit the DEMO SETTINGS at the top and rerun.")

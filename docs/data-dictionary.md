# Data dictionary

Generated from `src/pyequity/schema.py`, the single source of truth. Column order and dtypes below are exactly those returned by the library. Dates are `datetime64[ns]` (no timezone). Integer columns never hold missing values: a missing count becomes 0 with a logged warning, and missing is not the same as zero. Price columns are never filled.

Descriptions of fields as published by an exchange reflect the source's field names; units that were not independently verified are marked.

## `equity`

Daily equity prices (`stocks.get_history`). Raw, unadjusted. Source: NSE or BSE.

| Column | dtype | Description |
|---|---|---|
| `date` | `datetime64[ns]` | Trading date |
| `open` | `float64` | Opening price (INR) |
| `high` | `float64` | Day high (INR) |
| `low` | `float64` | Day low (INR) |
| `close` | `float64` | Closing price (INR) |
| `volume` | `int64` | Shares traded. NSE and BSE volumes differ (separate exchanges) |
| `trades` | `int64` | Number of trades |
| `symbol` | `object` | NSE symbol (for BSE rows, the NSE symbol requested) |
| `source` | `object` | `NSE` or `BSE` |

## `index`

Daily index levels (`fetch_index_history`). Source: NSE.

| Column | dtype | Description |
|---|---|---|
| `date` | `datetime64[ns]` | Trading date |
| `index_name` | `object` | NSE's own index name |
| `open` | `float64` | Opening index value |
| `high` | `float64` | Day high |
| `low` | `float64` | Day low |
| `close` | `float64` | Closing index value |
| `volume` | `int64` | Traded quantity as published by NSE |
| `source` | `object` | `NSE` |

## `fno`

Daily futures and options history (`fno.get_history`). Source: NSE.

| Column | dtype | Description |
|---|---|---|
| `date` | `datetime64[ns]` | Trading date |
| `symbol` | `object` | Underlying symbol |
| `instrument_type` | `object` | `FUTSTK`, `OPTSTK`, `FUTIDX` or `OPTIDX` |
| `expiry_date` | `datetime64[ns]` | Contract expiry date |
| `option_type` | `object` | `CE` or `PE` for options; blank for futures |
| `strike_price` | `float64` | Strike price for options; 0 or missing for futures as published by NSE |
| `open` | `float64` | Opening price |
| `high` | `float64` | Day high |
| `low` | `float64` | Day low |
| `close` | `float64` | Closing price |
| `settle_price` | `float64` | Settlement price |
| `volume` | `int64` | Traded quantity as published by NSE |
| `value` | `int64` | Traded value as published by NSE (unit not independently verified) |
| `open_interest` | `int64` | Open interest at day end |
| `change_in_oi` | `int64` | Change in open interest from the previous day |
| `underlying_value` | `float64` | Value of the underlying |
| `source` | `object` | `NSE_FO` |

## `corporate_actions`

Corporate actions by ex-date (`actions.get_actions`). Source: NSE.

| Column | dtype | Description |
|---|---|---|
| `ex_date` | `datetime64[ns]` | Ex-date |
| `symbol` | `object` | NSE symbol (the one requested) |
| `action_type` | `object` | Single label from the description: `DIVIDEND`, `BONUS`, `SPLIT`, `RIGHTS`, `BUYBACK`, `MERGER`, `OTHER`, or blank. Kept for compatibility; prefer `action_categories` |
| `action_detail` | `object` | NSE's own description text |
| `record_date` | `datetime64[ns]` | Record date |
| `source` | `object` | `NSE` |
| `isin` | `object` | ISIN of the security |
| `action_categories` | `object` | Pipe-separated categories in fixed order, e.g. `BONUS|SPLIT`. Values: BONUS, SPLIT, RIGHTS, DIVIDEND, BUYBACK, DEMERGER, MERGER, SCHEME_OF_ARRANGEMENT, AGM, EVOTING, OTHER |
| `bonus_new` | `float64` | Bonus `a` of `a:b` (new shares), NaN if none |
| `bonus_held` | `float64` | Bonus `b` of `a:b` (shares held), NaN if none |
| `split_old_fv` | `float64` | Face value before a split |
| `split_new_fv` | `float64` | Face value after a split |
| `rights_new` | `float64` | Rights `a` of `a:b` (new shares) |
| `rights_held` | `float64` | Rights `b` of `a:b` (shares held) |
| `rights_premium` | `float64` | Rights issue premium (INR per share) |
| `parse_status` | `object` | `ok`, or `needs_review` (demerger, merger, scheme, or text not parsed cleanly). Do not adjust prices from `needs_review` rows |

## `nav`

Mutual fund NAV (`mutual_funds.get_nav`). Source: mfapi.in, AMFI official files.

| Column | dtype | Description |
|---|---|---|
| `date` | `datetime64[ns]` | NAV date |
| `scheme_code` | `int64` | AMFI scheme code |
| `scheme_name` | `object` | Scheme name as published by the source |
| `nav` | `float64` | Net asset value per unit (INR) |
| `source` | `object` | `AMFI` (via mfapi.in) or `AMFI_OFFICIAL` (AMFI files) |

## `bulk_deals`

Bulk deals (`sebi.get_bulk_deals`). Source: NSE (SEBI-mandated disclosure).

| Column | dtype | Description |
|---|---|---|
| `date` | `datetime64[ns]` | Deal date |
| `symbol` | `object` | NSE symbol |
| `scrip_name` | `object` | Company name |
| `client_name` | `object` | Client that made the deal |
| `deal_type` | `object` | `BUY` or `SELL` |
| `quantity` | `int64` | Shares traded |
| `price` | `float64` | Trade or weighted average price (INR) |
| `source` | `object` | `SEBI_NSE` (API) or `SEBI_NSE_CSV` (latest-day file) |

## Sources and `source` values

| Value | Meaning |
|---|---|
| `NSE`, `BSE` | Equity, index and corporate-action rows from that exchange |
| `NSE_FO` | NSE derivatives |
| `AMFI` | NAV from mfapi.in (republishes AMFI data) |
| `AMFI_OFFICIAL` | NAV from AMFI's own published files |
| `SEBI_NSE`, `SEBI_NSE_CSV` | Bulk deals from NSE's API or latest-day CSV (SEBI-mandated disclosure) |
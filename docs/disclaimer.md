# Disclaimer and limitations

## Intended use
PyEquity is a data-access library for research and education. It does not
provide investment advice, trading signals, forecasts or order placement. How
you use the data is your responsibility. Check anything that matters against
the official NSE, BSE, AMFI and SEBI sources before acting on it.

## No warranty
The software is provided as is. Data may be late, wrong, missing or
withdrawn by its source. Do not use PyEquity as the sole basis for financial
decisions, and do not use it for real-time or latency-sensitive work: all data
is fetched on demand and is end-of-day.

## Where the data comes from
PyEquity fetches public data on demand and does not redistribute or host any
dataset. NSE and BSE endpoints are website endpoints, not published, supported
APIs. They can change, block automated access or disappear at any time.
Mutual fund NAVs come from mfapi.in, a community service that republishes AMFI
data, with AMFI's own files as a fallback. You are responsible for following
each source's terms of use.

## Known data limitations
- **Row caps.** NSE and BSE truncate long requests (about 70 rows for NSE, 31
  for BSE). Equity, index and F&O requests are split automatically so this does
  not lose data. Equity and index requests return nothing (and
  `stocks.get_history` raises `DataUnavailableError`) rather than a partial
  result. F&O, corporate-action and NAV requests can return partial data, but
  only together with an `IncompleteDataWarning` naming the missing ranges.
- **Bulk deals are capped.** NSE returns at most 70 rows per day, while a
  full day holds about 130. Only the latest trading day can be obtained
  completely. Every older capped day is named in an `IncompleteDataWarning` and
  in `df.attrs["capped_days"]`. Treat older bulk-deal history as incomplete.
- **Fallback data differs.** When NSE fails, equity history comes from BSE for
  the whole range. Closing prices differ slightly between the exchanges
  (about 0.1 to 0.6 percent in our checks) and volumes are different, because
  each exchange trades separately. The `source` column and a `FallbackWarning`
  tell you when this happened.
- **Adjusted prices cover bonuses and splits only.** Rights issues, demergers,
  mergers, schemes of arrangement and dividends are not adjusted, and
  `adjust_prices` warns when it skips a price-affecting action. Adjusted series
  are computed from NSE's action descriptions and can be wrong if a description
  is unusual. Pass raw prices once; adjusting twice double-adjusts.
- **Missing numbers become 0 in integer columns.** Missing volume, trades,
  open interest and similar counts are filled with 0 and a warning is logged.
  A missing value is not the same as a real zero.
- **Gap checks are heuristics.** There is no holiday calendar, so `validate`
  can flag a genuine market closure as a gap, and cannot prove that a result
  with no flagged gap is complete.
- **Empty is not proof.** NSE answers an unknown or renamed symbol the same
  way as a symbol with no actions, so an empty result does not prove the symbol
  is invalid.
- **Corporate action text is parsed, not guaranteed.** Rows with
  `parse_status == "needs_review"` must not be used for price adjustment.
- **F&O contracts.** Only the contracts and fields NSE publishes in its
  historical data are available. Units of `value` are as published by NSE and
  have not been independently verified.

## Reliability
Because the sources are unofficial, results can differ between runs. Run
`python tools/health_check.py` to see whether the endpoints currently respond
as PyEquity expects.
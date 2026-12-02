"""Quick health check of the NSE and BSE endpoints PyEquity uses.

Run manually, from the repository root, with internet access:

    python tools/health_check.py
    python tools/health_check.py --timeout 30 --only equity,bse
    python tools/health_check.py --skip bulk-csv

Not part of the library, and independent of the data-fetching code: it sends
one small read-only GET per endpoint, never calls a ``fetch_*`` function, never
touches the cache and writes nothing. NSE endpoint addresses are imported from
the connectors so they cannot drift; the BSE address is not a named constant in
bse.py, so it is repeated below and tests/unit/test_health_check.py fails if it
stops matching the connector.

PASS means "reachable and the body has the expected shape". It does not mean
data exists for the window: an empty answer is a valid answer.

Statuses: PASS, HTTP FAIL (non-200), TIMEOUT, UNEXPECTED (200 with the wrong
body), NETWORK (DNS, connection or SSL error) and SKIPPED (excluded by
--only/--skip, or its session could not be created).

Nothing sensitive is printed: no headers, cookies, response bodies or
exception messages, only the exception class name.

Exit code: 0 if nothing failed, 1 if any check failed, 2 for a usage error.
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from pyequity.connectors import bse, corporate, fno, indices, nse, sebi
from pyequity.connectors._session_utils import create_nse_session
from pyequity.connectors.symbol_map import get_bse_code
from pyequity.reliability.rate_limiter import RateLimiter

PASS = "PASS"
HTTP_FAIL = "HTTP FAIL"
TIMEOUT = "TIMEOUT"
UNEXPECTED = "UNEXPECTED"
NETWORK = "NETWORK"
SKIPPED = "SKIPPED"
FAILING = (HTTP_FAIL, TIMEOUT, UNEXPECTED, NETWORK)

SYMBOL = "RELIANCE"
INDEX_NAME = "NIFTY 50"
WINDOW_DAYS = 7              # small fixed window: a few rows at most
DEFAULT_TIMEOUT = 15.0       # seconds, per request
MIN_INTERVAL = 1.0           # seconds between two requests to the same host
JSON_MAX_BYTES = 512 * 1024  # a larger answer to these small probes is unexpected
CSV_MAX_BYTES = 16 * 1024    # only the header line is needed

# Not a named constant in bse.py; tests/unit/test_health_check.py checks it still matches.
BSE_PRICE_URL = "https://api.bseindia.com/BseIndiaAPI/api/StockpricesearchData/w"

# Check functions take the raw body and return (ok, detail).
Check = Callable[[bytes], Tuple[bool, str]]


@dataclass
class Result:
    group: str
    name: str
    status: str
    http: Optional[int] = None
    elapsed_ms: Optional[int] = None
    detail: str = ""


@dataclass
class Probe:
    key: str
    group: str
    label: str
    session: str          # "symbol" | "generic" (NSE sessions), "csv" or "bse"
    url: str
    params: Optional[Dict[str, str]]
    check: Check
    max_bytes: int = JSON_MAX_BYTES
    header_only: bool = False   # reading only the start of the body is enough


# ----------------------------------------------------------------- body checks
def _json(body: bytes) -> Any:
    return json.loads(body.decode("utf-8-sig"))


def check_equity(body: bytes) -> Tuple[bool, str]:
    text = body.decode("utf-8-sig", errors="replace").strip()
    if text in ("", "null", "[]"):
        return True, "empty answer"
    payload = json.loads(text)
    return (True, "") if isinstance(payload, list) else (False, "expected a JSON list")


def check_fno_history(body: bytes) -> Tuple[bool, str]:
    payload = _json(body)
    data = payload.get("data") if isinstance(payload, dict) else payload
    return (True, "") if isinstance(data, list) else (False, "no list of rows")


def check_fno_expiries(body: bytes) -> Tuple[bool, str]:
    payload = _json(body)
    if payload == {}:
        return True, "empty answer"
    if isinstance(payload, dict) and isinstance(payload.get("expiryDates"), list):
        return True, ""
    return False, "no list of expiry dates"


def check_corporate(body: bytes) -> Tuple[bool, str]:
    payload = _json(body)
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        payload = payload["data"]
    if isinstance(payload, list) and all(isinstance(r, dict) for r in payload):
        return True, ""
    return False, "expected a list of records"


def check_index_history(body: bytes) -> Tuple[bool, str]:
    payload = _json(body)
    if not isinstance(payload, dict):
        return False, "expected a JSON object"
    if payload.get("error"):
        return False, "NSE returned an error payload"
    return (True, "") if isinstance(payload.get("data"), list) else (False, "no list of rows")


def check_index_names(body: bytes) -> Tuple[bool, str]:
    payload = _json(body)
    pairs = payload.get("stn") if isinstance(payload, dict) else None
    if (isinstance(pairs, list) and pairs
            and all(isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, str) for v in p)
                    for p in pairs)):
        return True, ""
    return False, "unexpected index-name list"


def check_bulk_deals(body: bytes) -> Tuple[bool, str]:
    payload = _json(body)
    data = payload.get("data") if isinstance(payload, dict) else payload
    return (True, "") if isinstance(data, list) else (False, "no list of rows")


def check_bulk_csv(body: bytes) -> Tuple[bool, str]:
    first_line = body.decode("utf-8-sig", errors="replace").splitlines()[:1]
    header = [h.strip() for h in first_line[0].split(",")] if first_line else []
    missing = [c for c in sebi._CSV_REQUIRED if c not in header]
    return (True, "") if not missing else (False, "header does not match the expected layout")


def check_bse(body: bytes) -> Tuple[bool, str]:
    payload = _json(body)
    if not isinstance(payload, dict) or "StockData" not in payload:
        return False, "no StockData field"

    if payload["StockData"] is not None and not isinstance(payload["StockData"], list):
        return False, "StockData is not a list or null"

    return True, ""


# ---------------------------------------------------------------------- probes
def build_probes(today: date, symbol: str = SYMBOL) -> List[Probe]:
    """The endpoints to check. Parameters mirror what the connectors send."""
    start = today - timedelta(days=WINDOW_DAYS)
    d_from, d_to = start.strftime("%d-%m-%Y"), today.strftime("%d-%m-%Y")
    bse_url = (
        f"{BSE_PRICE_URL}?MonthDate={start.strftime('%d/%m/%Y')}&YearDate={today.strftime('%d/%m/%Y')}"
        f"&pageType=0&Scode={get_bse_code(symbol)}&Seg=C&rbType=D&SortOrder=true"
    )
    return [
        Probe("equity", "NSE", "Historical Data", "symbol", nse._URL,
              {"functionName": "getHistoricalTradeData", "symbol": symbol, "series": "EQ",
               "fromDate": d_from, "toDate": d_to}, check_equity),
        Probe("fno", "NSE", "F&O Historical", "generic", fno._HIST_URL,
              {"functionName": "getDerivativesHistoricalData", "symbol": symbol,
               "instrumentType": "FUTSTK", "year": "", "expiryDate": "", "strikePrice": "",
               "optionType": "", "fromDate": d_from, "toDate": d_to}, check_fno_history),
        Probe("fno-expiries", "NSE", "F&O Expiries", "generic", fno._INFO_URL,
              {"symbol": symbol}, check_fno_expiries),
        Probe("corporate", "NSE", "Corporate Actions", "generic", corporate._URL,
              {"index": "equities", "symbol": symbol, "from_date": d_from, "to_date": d_to},
              check_corporate),
        Probe("indices", "NSE", "Index History", "generic", indices._HISTORY_URL,
              {"indexType": INDEX_NAME, "from": d_from, "to": d_to}, check_index_history),
        Probe("index-names", "NSE", "Index Names", "generic", indices._NAMES_URL,
              None, check_index_names),
        Probe("bulk-deals", "NSE", "Bulk Deals (API)", "generic", sebi._API_URL,
              {"optionType": "bulk_deals", "from": d_from, "to": d_to}, check_bulk_deals),
        Probe("bulk-csv", "NSE", "Bulk Deals (CSV)", "csv", sebi._BULK_CSV_URLS[0], None,
              check_bulk_csv, max_bytes=CSV_MAX_BYTES, header_only=True),
        Probe("bse", "BSE", "Historical Data", "bse", bse_url, None, check_bse),
    ]


# -------------------------------------------------------------------- running
def classify_exception(exc: BaseException, timeout: float) -> Tuple[str, str]:
    """Map an exception to (status, detail). Never includes the exception message."""
    if isinstance(exc, requests.Timeout):          # before ConnectionError: ConnectTimeout is both
        return TIMEOUT, f"no response within {timeout:g} s"
    if isinstance(exc, requests.RequestException):
        return NETWORK, f"{type(exc).__name__}"
    return UNEXPECTED, f"{type(exc).__name__}"


def http_hint(code: int) -> str:
    if code in (401, 403, 429):
        return "possibly blocked or rate limited"
    if code >= 500:
        return "server error"
    return ""


def read_capped(response: Any, max_bytes: int) -> Tuple[bytes, bool]:
    """Read at most about ``max_bytes`` of the body. Returns (data, was_cut_short)."""
    chunks: List[bytes] = []
    total = 0
    for chunk in response.iter_content(chunk_size=8192):
        chunks.append(chunk)
        total += len(chunk)
        if total > max_bytes:
            return b"".join(chunks), True
    return b"".join(chunks), False


def run_probe(probe: Probe, session: Any, limiter: RateLimiter, timeout: float,
              clock: Callable[[], float] = time.monotonic) -> Result:
    """One GET, classified. Never raises."""
    result = Result(probe.group, probe.label, UNEXPECTED)
    limiter.wait(urlparse(probe.url).netloc)
    started = clock()
    response = None
    try:
        response = session.get(probe.url, params=probe.params, timeout=timeout, stream=True)
        result.http = response.status_code
        if response.status_code != 200:
            result.status, result.detail = HTTP_FAIL, http_hint(response.status_code)
        else:
            body, cut_short = read_capped(response, probe.max_bytes)
            if cut_short and not probe.header_only:
                result.detail = f"response larger than {probe.max_bytes // 1024} KB"
            else:
                try:
                    ok, detail = probe.check(body)
                except ValueError:                     # includes json.JSONDecodeError
                    ok, detail = False, "response is not JSON"
                except Exception:
                    ok, detail = False, "response has an unexpected structure"
                result.status, result.detail = (PASS if ok else UNEXPECTED), detail
    except Exception as exc:
        result.http = None
        result.status, result.detail = classify_exception(exc, timeout)
    finally:
        if response is not None:
            try:
                response.close()
            except Exception:
                pass
    result.elapsed_ms = int((clock() - started) * 1000)
    return result


def _csv_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(sebi._CSV_HEADERS)
    return session


def run_checks(
    probes: List[Probe],
    selected: Optional[List[str]] = None,
    skipped: Optional[List[str]] = None,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    nse_session_factory: Callable[..., Any] = create_nse_session,
    bse_session_factory: Callable[[], Any] = bse._create_bse_session,
    csv_session_factory: Callable[[], Any] = _csv_session,
    limiter: Optional[RateLimiter] = None,
    clock: Callable[[], float] = time.monotonic,
) -> List[Result]:
    """Run the selected probes in order and return one result per probe (plus warm-ups)."""
    limiter = limiter if limiter is not None else RateLimiter(MIN_INTERVAL)
    results: List[Result] = []
    chosen = [
        p for p in probes
        if (selected is None or p.key in selected)
        and not (skipped and p.key in skipped)
    ]

    sessions: Dict[str, Any] = {}
    failed_sessions: Dict[str, str] = {}

    try:
        for kind in ("generic", "symbol", "csv", "bse"):
            if not any(p.session == kind for p in chosen):
                continue

            label = {
                "generic": "Session warm-up (homepage)",
                "symbol": "Session warm-up (quote page)",
            }.get(kind)

            started = clock()

            try:
                if kind == "generic":
                    sessions[kind] = nse_session_factory(timeout=timeout)
                elif kind == "symbol":
                    sessions[kind] = nse_session_factory(SYMBOL, timeout=timeout)
                elif kind == "csv":
                    sessions[kind] = csv_session_factory()
                else:
                    sessions[kind] = bse_session_factory()

                if label:
                    results.append(
                        Result(
                            "NSE",
                            label,
                            PASS,
                            elapsed_ms=int((clock() - started) * 1000),
                            detail="session created",
                        )
                    )

            except Exception as exc:
                status, detail = classify_exception(exc, timeout)
                failed_sessions[kind] = detail

                if label:
                    results.append(
                        Result(
                            "NSE",
                            label,
                            status,
                            elapsed_ms=int((clock() - started) * 1000),
                            detail=detail,
                        )
                    )
                else:
                    group = next(p.group for p in chosen if p.session == kind)
                    results.append(
                        Result(group, f"Session ({kind})", status, detail=detail)
                    )

        for probe in probes:
            if probe not in chosen:
                why = (
                    "excluded by --skip"
                    if skipped and probe.key in skipped
                    else "not selected by --only"
                )
                results.append(
                    Result(probe.group, probe.label, SKIPPED, detail=why)
                )
            elif probe.session in failed_sessions:
                results.append(
                    Result(
                        probe.group,
                        probe.label,
                        SKIPPED,
                        detail="session could not be created",
                    )
                )
            else:
                results.append(
                    run_probe(
                        probe,
                        sessions[probe.session],
                        limiter,
                        timeout,
                        clock,
                    )
                )

    finally:
        for session in sessions.values():
            try:
                session.close()
            except Exception:
                pass

    return results

# ------------------------------------------------------------------- reporting
def exit_code(results: List[Result]) -> int:
    return 1 if any(r.status in FAILING for r in results) else 0


def format_report(results: List[Result]) -> str:
    lines = ["PyEquity Endpoint Health Check"]
    for group in ("NSE", "BSE"):
        rows = [r for r in results if r.group == group]
        if not rows:
            continue
        lines += ["", group]
        for r in rows:
            http = str(r.http) if r.http is not None else "-"
            ms = f"{r.elapsed_ms} ms" if r.elapsed_ms is not None else ""
            line = f"  {r.name:<30}{r.status:<12}{http:<6}{ms:<10}{r.detail}"
            lines.append(line.rstrip())
    counts = {s: sum(1 for r in results if r.status == s) for s in (PASS,) + FAILING + (SKIPPED,)}
    lines += ["", "Summary: " + ", ".join(f"{n} {s}" for s, n in counts.items())]
    lines.append("Result: " + ("FAILED" if exit_code(results) else "OK"))
    return "\n".join(lines)


def _keys(value: Optional[str], valid: List[str], parser: argparse.ArgumentParser) -> Optional[List[str]]:
    if value is None:
        return None
    keys = [k.strip() for k in value.split(",") if k.strip()]
    unknown = [k for k in keys if k not in valid]
    if unknown:
        parser.error(f"unknown endpoint(s): {', '.join(unknown)}. Valid: {', '.join(valid)}")
    return keys


def main(argv: Optional[List[str]] = None) -> int:
    probes = build_probes(date.today())
    valid = [p.key for p in probes]
    parser = argparse.ArgumentParser(description="Check that the NSE and BSE endpoints PyEquity uses respond.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                        help=f"seconds to wait per request (default {DEFAULT_TIMEOUT:g})")
    parser.add_argument("--only", help="comma-separated endpoints to check: " + ", ".join(valid))
    parser.add_argument("--skip", help="comma-separated endpoints to leave out")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be greater than 0")
    selected, skipped = _keys(args.only, valid, parser), _keys(args.skip, valid, parser)
    if not [p for p in probes if (selected is None or p.key in selected) and not (skipped and p.key in skipped)]:
        parser.error("no endpoints left to check")

    print("Checking endpoints (opening NSE sessions takes a few seconds)...", file=sys.stderr)
    results = run_checks(probes, selected, skipped, args.timeout)
    print(format_report(results))
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())

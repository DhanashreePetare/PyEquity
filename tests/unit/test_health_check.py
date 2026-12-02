"""Offline tests for tools/health_check.py.

The script is loaded from its file (tools/ is not a package). Sessions are
fakes and the real network is blocked, so nothing here sends a request or
sleeps. Live behaviour can only be checked by running the script itself.
"""
import ast
import importlib.util
import inspect
import sys
from datetime import date
from pathlib import Path

import pytest
import requests

from pyequity.connectors import bse, corporate, fno, indices, nse, sebi
from pyequity.reliability.rate_limiter import RateLimiter
import pyequity.connectors._session_utils as session_utils

HC_PATH = Path(__file__).resolve().parents[2] / "tools" / "health_check.py"
_spec = importlib.util.spec_from_file_location("health_check", HC_PATH)
hc = importlib.util.module_from_spec(_spec)
sys.modules["health_check"] = hc
_spec.loader.exec_module(hc)

TODAY = date(2026, 3, 10)

VALID = {                                   # a well-formed answer for every probe
    "equity": b'[{"CH_TIMESTAMP": "2026-03-09"}]',
    "fno": b'{"data": []}',
    "fno-expiries": b'{"expiryDates": ["27-Mar-2026"]}',
    "corporate": b"[]",
    "indices": b'{"data": []}',
    "index-names": b'{"stn": [["NIFTY 50", "Nifty 50"]]}',
    "bulk-deals": b'{"data": []}',
    "bulk-csv": b"Date,Symbol,Security Name,Client Name,Buy/Sell,Quantity Traded,Trade Price / Wght. Avg. Price\n",
    "bse": b'{"StockData": null}',
}


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("a test tried to use the real network")

    monkeypatch.setattr(requests.sessions.Session, "request", blocked)
    monkeypatch.setattr("time.sleep", lambda seconds: None)


class FakeResponse:
    def __init__(self, body=b"", status=200, headers=None, chunk_log=None):
        self._body, self.status_code = body, status
        self.headers = headers or {}
        self.closed = False
        self._chunk_log = chunk_log

    def iter_content(self, chunk_size=8192):
        for i in range(0, len(self._body), chunk_size):
            if self._chunk_log is not None:
                self._chunk_log.append(i)
            yield self._body[i:i + chunk_size]

    def close(self):
        self.closed = True


class FakeSession:
    """Answers each request by calling ``serve(url, params)``."""

    def __init__(self, serve, name="session"):
        self.serve, self.name, self.calls = serve, name, []
        self.closed = False

    def get(self, url, params=None, timeout=None, stream=False):
        self.calls.append({"url": url, "params": params, "timeout": timeout, "stream": stream})
        return self.serve(url, params)

    def close(self):
        self.closed = True


def probes():
    return hc.build_probes(TODAY)


def by_key(key):
    return next(p for p in probes() if p.key == key)


def valid_server(url, params):
    for p in probes():
        if url == p.url and params == p.params:
            return FakeResponse(VALID[p.key])
    raise AssertionError(f"unexpected request {url} {params}")


def no_wait_limiter():
    return RateLimiter(0.0)


def run_one(probe, serve, timeout=15.0):
    return hc.run_probe(probe, FakeSession(serve), no_wait_limiter(), timeout, clock=lambda: 0.0)


def run_all(selected=None, skipped=None, nse_factory=None, bse_factory=None, csv_factory=None,
            serve=valid_server, limiter=None):
    sessions = {"generic": FakeSession(serve, "generic"), "symbol": FakeSession(serve, "symbol"),
                "csv": FakeSession(serve, "csv"), "bse": FakeSession(serve, "bse")}
    made = []

    def default_nse(symbol=None, timeout=15):
        made.append(symbol)
        return sessions["symbol" if symbol else "generic"]

    results = hc.run_checks(
        probes(), selected, skipped, 15.0,
        nse_session_factory=nse_factory or default_nse,
        bse_session_factory=bse_factory or (lambda: sessions["bse"]),
        csv_session_factory=csv_factory or (lambda: sessions["csv"]),
        limiter=limiter or no_wait_limiter(), clock=lambda: 0.0)
    return results, sessions, made


def status_of(results, name):
    return next(r for r in results if r.name == name).status


# ------------------------------------------------------------ the probe set
def test_probe_set_is_eight_nse_and_one_bse_with_unique_keys():
    ps = probes()
    assert [p.group for p in ps].count("NSE") == 8 and [p.group for p in ps].count("BSE") == 1
    assert len({p.key for p in ps}) == 9
    assert {p.key for p in ps} == set(VALID)


def test_windows_are_small_and_use_each_endpoints_date_format():
    assert by_key("equity").params["fromDate"] == "03-03-2026" and by_key("equity").params["toDate"] == "10-03-2026"
    assert "MonthDate=03/03/2026&YearDate=10/03/2026" in by_key("bse").url
    assert by_key("indices").params["from"] == "03-03-2026"


# ------------------------------------------------------------- drift guards
def test_nse_addresses_come_from_the_connectors_and_are_not_repeated_in_the_script():
    expected = {"equity": nse._URL, "fno": fno._HIST_URL, "fno-expiries": fno._INFO_URL,
                "corporate": corporate._URL, "indices": indices._HISTORY_URL,
                "index-names": indices._NAMES_URL, "bulk-deals": sebi._API_URL,
                "bulk-csv": sebi._BULK_CSV_URLS[0]}
    for key, url in expected.items():
        assert by_key(key).url == url, key
    assert "nseindia.com" not in HC_PATH.read_text()        # no copy that could go stale


def test_bse_address_and_query_still_match_the_connector():
    source = inspect.getsource(bse)
    assert hc.BSE_PRICE_URL in source                       # fails if bse.py changes its address
    url = by_key("bse").url
    for fragment in ("MonthDate=", "&YearDate=", "&pageType=0", "&Scode=", "&Seg=C", "&rbType=D",
                     "&SortOrder=true"):
        assert fragment in source and fragment in url, fragment
    assert "Scode=500325" in url                            # the project's own symbol map


@pytest.mark.parametrize("key,module", [
    ("equity", nse), ("fno", fno), ("fno-expiries", fno), ("corporate", corporate),
    ("indices", indices), ("bulk-deals", sebi),
])
def test_every_request_parameter_name_exists_in_the_connector(key, module):
    source = inspect.getsource(module)
    for name in by_key(key).params:
        assert f'"{name}"' in source, (key, name)


# ----------------------------------------------------------------- statuses
def test_pass_records_http_code_and_elapsed_time():
    ticks = iter([0.0, 0.25])
    session = FakeSession(lambda u, p: FakeResponse(VALID["bse"]))
    r = hc.run_probe(by_key("bse"), session, no_wait_limiter(), 15.0, clock=lambda: next(ticks))
    assert (r.status, r.http, r.elapsed_ms) == (hc.PASS, 200, 250)
    assert session.calls[0]["stream"] is True and session.calls[0]["timeout"] == 15.0


@pytest.mark.parametrize("code,hint", [(403, "blocked"), (429, "rate limited"), (500, "server error"),
                                       (503, "server error"), (404, "")])
def test_non_200_is_an_http_failure_with_the_code(code, hint):
    r = run_one(by_key("equity"), lambda u, p: FakeResponse(b"x", status=code))
    assert (r.status, r.http) == (hc.HTTP_FAIL, code)
    assert hint in r.detail


@pytest.mark.parametrize("exc", [requests.ReadTimeout("slow"), requests.ConnectTimeout("slow")])
def test_timeouts_are_reported_as_timeout_including_connect_timeouts(exc):
    def serve(url, params):
        raise exc

    r = run_one(by_key("bse"), serve, timeout=7)
    assert r.status == hc.TIMEOUT and r.http is None and "7 s" in r.detail


@pytest.mark.parametrize("exc", [requests.ConnectionError("x"), requests.exceptions.SSLError("x"),
                                 requests.exceptions.ChunkedEncodingError("x")])
def test_connection_dns_and_ssl_errors_are_network(exc):
    def serve(url, params):
        raise exc

    r = run_one(by_key("bse"), serve)
    assert r.status == hc.NETWORK and r.detail == type(exc).__name__


def test_an_unexpected_exception_is_unexpected_not_a_crash():
    def serve(url, params):
        raise RuntimeError("boom")

    r = run_one(by_key("bse"), serve)
    assert (r.status, r.detail) == (hc.UNEXPECTED, "RuntimeError")


def test_the_response_is_always_closed():
    resp = FakeResponse(VALID["bse"])
    run_one(by_key("bse"), lambda u, p: resp)
    assert resp.closed
    bad = FakeResponse(b"x", status=500)
    run_one(by_key("bse"), lambda u, p: bad)
    assert bad.closed


# ------------------------------------------------------------ body checks
GOOD_BAD = [
    ("equity", [b'[{"a": 1}]', b"null", b"[]", b""], [b'{"a": 1}', b'"text"']),
    ("fno", [b'{"data": []}', b"[]"], [b'{"x": 1}', b'"s"']),
    ("fno-expiries", [b"{}", b'{"expiryDates": ["27-Mar-2026"]}'], [b'{"x": 1}', b"[]"]),
    ("corporate", [b"[]", b'{"data": [{"a": 1}]}'], [b"[1]", b'{"x": 1}']),
    ("indices", [b'{"data": []}'], [b'{"error": true, "data": []}', b"[]", b'{"x": 1}']),
    ("index-names", [VALID["index-names"]], [b'{"stn": []}', b'{"stn": [["A"]]}', b"{}"]),
    ("bulk-deals", [b'{"data": []}', b"[]"], [b'{"x": 1}', b'"s"']),
    ("bulk-csv", [VALID["bulk-csv"]], [b"a,b,c\n", b""]),
    ("bse", [b'{"StockData": null}', b'{"StockData": []}'], [b"{}", b"[]"]),
]


@pytest.mark.parametrize("key,good,bad", GOOD_BAD, ids=[g[0] for g in GOOD_BAD])
def test_body_shape_decides_pass_or_unexpected(key, good, bad):
    for body in good:
        assert run_one(by_key(key), lambda u, p, b=body: FakeResponse(b)).status == hc.PASS, (key, body)
    for body in bad:
        r = run_one(by_key(key), lambda u, p, b=body: FakeResponse(b))
        assert (r.status, r.http) == (hc.UNEXPECTED, 200), (key, body)
        assert r.detail


def test_a_non_json_body_says_so():
    r = run_one(by_key("bse"), lambda u, p: FakeResponse(b"<html>blocked</html>"))
    assert (r.status, r.detail) == (hc.UNEXPECTED, "response is not JSON")


def test_an_empty_answer_still_passes_and_is_labelled():
    r = run_one(by_key("equity"), lambda u, p: FakeResponse(b"null"))
    assert (r.status, r.detail) == (hc.PASS, "empty answer")


# ---------------------------------------------------------- download limits
def test_an_oversized_json_answer_is_unexpected():
    big = b"[" + b"1," * (hc.JSON_MAX_BYTES // 2 + 10) + b"1]"
    r = run_one(by_key("corporate"), lambda u, p: FakeResponse(big))
    assert r.status == hc.UNEXPECTED and "larger than 512 KB" in r.detail


def test_the_csv_probe_stops_reading_after_the_header():
    header = VALID["bulk-csv"]
    body = header + b"x" * (10 * 1024 * 1024)               # a 10 MB file
    read = []
    r = run_one(by_key("bulk-csv"), lambda u, p: FakeResponse(body, chunk_log=read))
    assert r.status == hc.PASS
    assert len(read) * 8192 <= hc.CSV_MAX_BYTES + 2 * 8192  # never anywhere near the whole file


# ------------------------------------------------------------------ secrets
def test_no_header_cookie_body_or_exception_message_is_ever_printed():
    secret = "SECRET-TOKEN-123"

    def serve(url, params):
        if "StockpricesearchData" in url:
            raise requests.ConnectionError(f"proxy http://user:{secret}@proxy failed")
        return FakeResponse(f"<html>{secret}</html>".encode(), status=403,
                            headers={"Set-Cookie": f"session={secret}", "Authorization": secret})

    results, _, _ = run_all(serve=serve)
    report = hc.format_report(results)
    assert secret not in report and "Set-Cookie" not in report and "proxy" not in report


# ------------------------------------------------------------ orchestration
def test_all_healthy_gives_exit_zero_and_one_session_per_kind():
    results, sessions, made = run_all()
    assert made == [None, "RELIANCE"]                        # one generic and one quote-page session
    assert len(results) == 2 + 9 and hc.exit_code(results) == 0
    assert {r.status for r in results} == {hc.PASS}
    served_by = {c["params"]["functionName"]: s for s in sessions.values() for c in s.calls
                 if c["params"] and "functionName" in c["params"]}
    assert served_by["getHistoricalTradeData"] is sessions["symbol"]    # needs the quote-page session
    assert served_by["getDerivativesHistoricalData"] is sessions["generic"]
    assert sessions["bse"].calls[0]["url"].startswith(hc.BSE_PRICE_URL)
    assert sessions["csv"].calls[0]["url"] == sebi._BULK_CSV_URLS[0]

def test_all_created_sessions_are_closed_after_checks():
    _, sessions, _ = run_all()
    assert all(session.closed for session in sessions.values())

def test_one_request_per_endpoint_and_none_repeated():
    _, sessions, _ = run_all()
    assert sum(len(s.calls) for s in sessions.values()) == 9


def test_a_failed_nse_warmup_skips_nse_probes_but_bse_and_csv_still_run():
    def failing_nse(symbol=None, timeout=15):
        raise requests.ConnectTimeout("slow")

    results, sessions, _ = run_all(nse_factory=failing_nse)
    assert status_of(results, "Session warm-up (homepage)") == hc.TIMEOUT
    assert status_of(results, "Corporate Actions") == hc.SKIPPED
    assert next(r for r in results if r.name == "Corporate Actions").detail == "session could not be created"
    assert status_of(results, "Bulk Deals (CSV)") == hc.PASS
    assert [r.status for r in results if r.group == "BSE"] == [hc.PASS]
    assert hc.exit_code(results) == 1                        # the failed warm-up itself fails the run


def test_only_the_quote_page_session_failing_skips_just_the_equity_probe():
    def nse_factory(symbol=None, timeout=15):
        if symbol:
            raise requests.ConnectionError("x")
        return FakeSession(valid_server)

    results, _, _ = run_all(nse_factory=nse_factory)
    # NSE and BSE both have a row named "Historical Data", so select by group
    nse_rows = [r for r in results if r.group == "NSE" and r.name == "Historical Data"]
    assert [r.status for r in nse_rows] == [hc.SKIPPED]
    assert [r.status for r in results if r.group == "BSE"] == [hc.PASS]
    assert status_of(results, "F&O Historical") == hc.PASS
    assert status_of(results, "Session warm-up (quote page)") == hc.NETWORK


def test_only_selects_endpoints_and_does_not_open_unneeded_sessions():
    results, _, made = run_all(selected=["bse"])
    assert made == []                                        # no NSE session was created
    assert status_of(results, "Corporate Actions") == hc.SKIPPED
    assert next(r for r in results if r.name == "Corporate Actions").detail == "not selected by --only"
    assert [r.status for r in results if r.group == "BSE"] == [hc.PASS]
    assert hc.exit_code(results) == 0                        # skipped is not a failure


def test_skip_excludes_endpoints_with_a_reason():
    results, sessions, made = run_all(skipped=["bulk-csv", "equity"])
    assert made == [None]                                    # the quote-page session is no longer needed
    assert next(r for r in results if r.name == "Bulk Deals (CSV)").detail == "excluded by --skip"
    assert sessions["csv"].calls == []
    assert hc.exit_code(results) == 0


def test_requests_to_the_same_host_are_spaced_by_the_project_rate_limiter():
    now = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(round(seconds, 6))
        now[0] += seconds

    limiter = RateLimiter(1.0, clock=lambda: now[0], sleep=sleep)
    run_all(limiter=limiter)
    # 7 probes on www.nseindia.com -> 6 waits of one interval; the CSV (nsearchives) and BSE hosts are separate
    assert sleeps == [1.0] * 6


def test_one_failing_probe_does_not_stop_the_others():
    def serve(url, params):
        if params and params.get("functionName") == "getDerivativesHistoricalData":
            return FakeResponse(b"x", status=500)
        return valid_server(url, params)

    results, _, _ = run_all(serve=serve)
    assert status_of(results, "F&O Historical") == hc.HTTP_FAIL
    assert sum(1 for r in results if r.status == hc.PASS) == 10
    assert hc.exit_code(results) == 1


# ---------------------------------------------------------------- reporting
def test_report_layout_and_summary():
    results = [
        hc.Result("NSE", "Historical Data", hc.PASS, 200, 388),
        hc.Result("NSE", "Corporate Actions", hc.HTTP_FAIL, 403, 120, "possibly blocked or rate limited"),
        hc.Result("NSE", "Index Names", hc.SKIPPED, detail="excluded by --skip"),
        hc.Result("BSE", "Historical Data", hc.TIMEOUT, None, 15000, "no response within 15 s"),
    ]
    lines = hc.format_report(results).splitlines()
    assert lines[0] == "PyEquity Endpoint Health Check"
    assert lines.index("NSE") < lines.index("BSE")
    assert "  Historical Data               PASS        200   388 ms" in lines
    assert any(line.startswith("  Corporate Actions") and "HTTP FAIL" in line and "403" in line
               for line in lines)
    assert any("TIMEOUT" in line and "15000 ms" in line for line in lines)
    assert "Summary: 1 PASS, 1 HTTP FAIL, 1 TIMEOUT, 0 UNEXPECTED, 0 NETWORK, 1 SKIPPED" in lines
    assert lines[-1] == "Result: FAILED"


def test_exit_code_is_zero_only_when_nothing_failed():
    ok = [hc.Result("NSE", "a", hc.PASS), hc.Result("NSE", "b", hc.SKIPPED)]
    assert hc.exit_code(ok) == 0
    for bad in (hc.HTTP_FAIL, hc.TIMEOUT, hc.UNEXPECTED, hc.NETWORK):
        assert hc.exit_code(ok + [hc.Result("BSE", "c", bad)]) == 1


# ---------------------------------------------------------------------- CLI
def test_main_prints_the_report_and_returns_the_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(hc, "run_checks", lambda *a, **k: [hc.Result("NSE", "Historical Data", hc.PASS, 200, 5)])
    assert hc.main([]) == 0
    assert "Result: OK" in capsys.readouterr().out
    monkeypatch.setattr(hc, "run_checks", lambda *a, **k: [hc.Result("BSE", "Historical Data", hc.TIMEOUT)])
    assert hc.main(["--timeout", "3"]) == 1


def test_main_passes_options_through(monkeypatch):
    seen = {}

    def fake_run(probes_, selected, skipped, timeout):
        seen.update(selected=selected, skipped=skipped, timeout=timeout)
        return [hc.Result("NSE", "x", hc.PASS)]

    monkeypatch.setattr(hc, "run_checks", fake_run)
    hc.main(["--only", "bse, equity", "--skip", "equity", "--timeout", "2.5"])
    assert seen == {"selected": ["bse", "equity"], "skipped": ["equity"], "timeout": 2.5}


@pytest.mark.parametrize("argv", [["--only", "nonsense"], ["--skip", "equity,typo"], ["--timeout", "0"],
                                  ["--timeout", "-3"], ["--only", "bse", "--skip", "bse"]])
def test_bad_arguments_exit_with_code_two_and_check_nothing(monkeypatch, argv):
    monkeypatch.setattr(hc, "run_checks", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(SystemExit) as exc:
        hc.main(argv)
    assert exc.value.code == 2


# ------------------------------------------------------------- independence
def test_script_never_calls_fetch_functions_or_writes_files():
    tree = ast.parse(HC_PATH.read_text())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not [n for n in names | attrs if n.startswith("fetch_")]
    assert "open" not in names
    assert not {"to_csv", "write", "write_text", "write_bytes", "DiskCache"} & (names | attrs)
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert not {"get_default_cache", "DiskCache"} & imported


@pytest.mark.parametrize("body", [
    b'{"StockData": "invalid"}',
    b'{"StockData": 123}',
    b'{"StockData": {}}',
    b'{"StockData": false}',
])
def test_bse_rejects_invalid_stockdata_types(body):
    assert hc.check_bse(body) == (False, "StockData is not a list or null")

def test_nse_session_factory_uses_configured_timeout(monkeypatch):
    class FakeRequestsSession:
        def __init__(self):
            self.headers = {}
            self.timeouts = []
            self.closed = False

        def get(self, url, timeout=None):
            self.timeouts.append(timeout)

        def close(self):
            self.closed = True

    fake_session = FakeRequestsSession()

    monkeypatch.setattr(
        session_utils.requests,
        "Session",
        lambda: fake_session,
    )
    monkeypatch.setattr(session_utils.time, "sleep", lambda _: None)

    session = session_utils.create_nse_session(
        "RELIANCE",
        timeout=2.5,
    )

    assert session is fake_session
    assert fake_session.timeouts == [2.5, 2.5]
    assert fake_session.closed is False


def test_nse_session_factory_closes_session_when_warmup_fails(monkeypatch):
    class FakeRequestsSession:
        def __init__(self):
            self.headers = {}
            self.closed = False

        def get(self, url, timeout=None):
            raise RuntimeError("warmup failed")

        def close(self):
            self.closed = True

    fake_session = FakeRequestsSession()

    monkeypatch.setattr(
        session_utils.requests,
        "Session",
        lambda: fake_session,
    )

    with pytest.raises(RuntimeError, match="warmup failed"):
        session_utils.create_nse_session(timeout=2.5)

    assert fake_session.closed is True

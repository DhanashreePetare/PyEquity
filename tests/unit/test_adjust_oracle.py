"""Independent check of ``adjust_prices`` against exact fraction arithmetic, and the
defensive edge branches (offline).

The oracle re-derives every adjusted value from the raw prices and the documented rules
using ``fractions.Fraction``, never the engine's own helpers:

* a row dated ``d`` is scaled by the product of the factors of events with ``ex_date > d``;
* events dated after the last price row are not applied;
* bonus ``a:b`` gives ``b / (a + b)``, a split ``old -> new`` gives ``new / old``.
"""
import logging
import random
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from pyequity.api._errors import DataQualityWarning, IncompleteDataWarning
from pyequity.processing.adjust import adjust_prices

NAN = float("nan")
DAYS = pd.bdate_range("2023-01-02", "2024-12-31")


def action(categories, ex, bonus=(NAN, NAN), split=(NAN, NAN), **overrides):
    row = {"ex_date": ex, "symbol": "TEST", "action_type": "", "action_detail": "x",
           "record_date": pd.NaT, "source": "NSE", "isin": "INE000000000",
           "action_categories": categories, "bonus_new": bonus[0], "bonus_held": bonus[1],
           "split_old_fv": split[0], "split_new_fv": split[1], "rights_new": NAN,
           "rights_held": NAN, "rights_premium": NAN, "parse_status": "ok"}
    row.update(overrides)
    return row


def actions(*rows):
    df = pd.DataFrame(list(rows))
    df["ex_date"] = pd.to_datetime(df["ex_date"])
    return df


def prices(days=DAYS, drop_on=None):
    n = len(days)
    close = 100.0 + np.arange(n) * 0.37
    if drop_on is not None:                       # price halves on the ex-date, like a 1:1 bonus
        close = np.where(days >= pd.Timestamp(drop_on), close / 2, close)
    return pd.DataFrame({
        "date": days.astype("datetime64[ns]"), "open": close * 1.01, "high": close * 1.03,
        "low": close * 0.97, "close": close,
        "volume": np.arange(n, dtype="int64") * 120 + 5000,
        "trades": np.arange(n, dtype="int64") + 10, "symbol": "TEST", "source": "NSE",
    }).astype({"symbol": object, "source": object})


def run(px, acts):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = adjust_prices(px, acts)
    return out, {w.category for w in caught}


# ---- exact-fraction oracle -------------------------------------------------------

def random_case(rng):
    rows, events = [], []
    for _ in range(rng.randint(1, 4)):
        ex = pd.Timestamp("2023-02-01") + pd.Timedelta(days=rng.randint(0, 760))  # may be a weekend
        if rng.random() < 0.5:
            a, b = rng.randint(1, 5), rng.randint(1, 5)
            rows.append(action("BONUS", ex, bonus=(a, b)))
            events.append((ex, Fraction(b, a + b)))
        else:
            old, new = rng.choice([10, 5, 2, 1]), rng.choice([1, 2, 5, 10])
            if old == new:
                new = 1 if old != 1 else 2
            rows.append(action("SPLIT", ex, split=(old, new)))
            events.append((ex, Fraction(new, old)))
    return rows, events


def exact_factors(px, events):
    last = px["date"].max()
    factors = [Fraction(1)] * len(px)
    for ex, f in events:
        if ex > last:                              # not applied: has not happened in the data
            continue
        factors = [x * f if d < ex else x for x, d in zip(factors, px["date"])]
    return factors


def test_adjusted_values_match_exact_fraction_arithmetic():
    rng, px, ties = random.Random(7), prices(), 0
    for case in range(120):
        rows, events = random_case(rng)
        out, _ = run(px, actions(*rows))
        factors = exact_factors(px, events)
        expected_close = np.array([float(Fraction(c) * f) for c, f in zip(px["close"], factors)])
        np.testing.assert_allclose(out["close"], expected_close, rtol=1e-12, atol=0,
                                   err_msg=f"case {case}")
        for v_in, f, v_out in zip(px["volume"], factors, out["volume"]):
            quotient = Fraction(int(v_in)) / f
            exact = round(quotient)                # Fraction rounds half to even
            if quotient.denominator == 2:          # exact tie: float factor may land one share off
                ties += 1
                assert abs(int(v_out) - exact) <= 1, f"case {case}: tie off by more than one"
            else:
                assert int(v_out) == exact, f"case {case}: {v_in} / {f}"
        assert list(out.columns) == list(px.columns) and out.index.equals(px.index)
        assert (out["date"] == px["date"]).all()
    assert ties > 0, "the random cases never produced an exact tie; the tie rule is untested"


def test_event_after_the_last_price_row_is_not_applied():
    px = prices(pd.bdate_range("2024-10-21", "2024-11-01"))
    out, categories = run(px, actions(action("BONUS", "2024-11-04", bonus=(1, 1))))
    pd.testing.assert_frame_equal(out, px, check_exact=True)
    assert categories == set()


def test_event_on_the_last_price_date_is_applied_to_earlier_rows_only():
    px = prices(pd.bdate_range("2024-10-21", "2024-11-01"), drop_on="2024-11-01")
    out, _ = run(px, actions(action("BONUS", "2024-11-01", bonus=(1, 1))))
    assert out["close"].iloc[-1] == px["close"].iloc[-1]
    np.testing.assert_allclose(out["close"].iloc[:-1], px["close"].iloc[:-1] / 2, rtol=1e-12)


def test_actions_for_another_symbol_or_in_other_case_are_matched_per_symbol():
    px = prices(pd.bdate_range("2024-10-21", "2024-11-01"), drop_on="2024-10-28")
    other, _ = run(px, actions(action("BONUS", "2024-10-28", bonus=(1, 1), symbol="OTHER")))
    pd.testing.assert_frame_equal(other, px, check_exact=True)       # not applied to TEST
    lower, _ = run(px, actions(action("BONUS", "2024-10-28", bonus=(1, 1), symbol="test")))
    assert lower["close"].iloc[0] == pytest.approx(px["close"].iloc[0] / 2)


# ---- defensive branches ----------------------------------------------------------

@pytest.fixture
def halved():
    return prices(pd.bdate_range("2024-10-21", "2024-11-01"), drop_on="2024-10-28")


@pytest.mark.parametrize("overrides", [
    {"bonus_new": "abc"},                  # a ratio that is not a number
    {"bonus_new": True},                   # booleans are not numbers
    {"bonus_new": float("inf")},           # not finite
    {"action_categories": None},           # category missing
    {"action_categories": NAN},
    {"action_categories": 5},              # category of the wrong type
])
def test_unusable_ratio_or_category_is_skipped_with_a_warning_never_guessed(halved, overrides):
    out, categories = run(halved, actions(action("BONUS", "2024-10-28", bonus=(1, 1), **overrides)))
    pd.testing.assert_frame_equal(out, halved, check_exact=True)
    assert categories == {IncompleteDataWarning}


@pytest.mark.parametrize("column", ["source", "trades"])
def test_optional_columns_may_be_absent(halved, column):
    out, categories = run(halved.drop(columns=[column]),
                          actions(action("BONUS", "2024-10-28", bonus=(1, 1))))
    assert column not in out.columns
    assert out["close"].iloc[0] == pytest.approx(halved["close"].iloc[0] / 2)
    assert categories == set()


@pytest.mark.parametrize("bad_date,bad_value", [("2024-10-28", NAN),    # ex-date close missing
                                                ("2024-10-25", 0.0)])   # previous close not positive
def test_continuity_check_is_skipped_when_a_close_cannot_be_compared(halved, bad_date, bad_value):
    px = halved.copy()
    px.loc[px["date"] == pd.Timestamp(bad_date), "close"] = bad_value
    out, categories = run(px, actions(action("BONUS", "2024-10-28", bonus=(1, 1))))
    assert DataQualityWarning not in categories and not out.empty


def test_continuity_failure_still_warns_when_both_closes_are_valid():
    smooth = prices(pd.bdate_range("2024-10-21", "2024-11-01"))      # looks already adjusted
    _, categories = run(smooth, actions(action("BONUS", "2024-10-28", bonus=(1, 1))))
    assert categories == {DataQualityWarning}


def test_inputs_are_never_modified(halved):
    acts = actions(action("BONUS", "2024-10-28", bonus=(1, 1)))
    before_px, before_acts = halved.copy(deep=True), acts.copy(deep=True)
    run(halved, acts)
    pd.testing.assert_frame_equal(halved, before_px, check_exact=True)
    pd.testing.assert_frame_equal(acts, before_acts, check_exact=True)


def test_missing_required_column_fails_safe_with_an_empty_frame(halved, caplog):
    with caplog.at_level(logging.ERROR, logger="pyequity.processing.adjust"):
        out, _ = run(halved.drop(columns=["close"]),
                     actions(action("BONUS", "2024-10-28", bonus=(1, 1))))
    assert out.empty and caplog.records

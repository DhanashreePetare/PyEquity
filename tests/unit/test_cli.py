
import pandas as pd
import pytest

from pyequity.cli import main as cli


def test_analyze_frame():

    df = pd.DataFrame({
        "close": [100.0, 105.0, 110.0]
    })

    result = cli.analyze_frame(df)

    assert result["records"] == 3
    assert result["average_close"] == pytest.approx(105.0)
    assert result["percentage_change"] == pytest.approx(10.0)


def test_analyze_without_close_column():

    df = pd.DataFrame({
        "price": [100, 110]
    })

    with pytest.raises(ValueError):
        cli.analyze_frame(df)


def test_export_csv_to_json(tmp_path):

    source = tmp_path / "prices.csv"

    pd.DataFrame({
        "close": [100, 110]
    }).to_csv(source, index=False)

    destination = cli.export_file(
        str(source),
        "json",
    )

    assert destination.exists()

    result = pd.read_json(destination)

    assert result["close"].tolist() == [100, 110]


def test_batch_download_continues_after_failure(
    monkeypatch,
    tmp_path,
):

    def fake_history(symbol, *args, **kwargs):

        if symbol == "BAD":
            raise RuntimeError("Test failure")

        return pd.DataFrame({
            "date": ["2025-01-01"],
            "close": [100.0],
        })

    monkeypatch.setattr(
        cli.stocks,
        "get_history",
        fake_history,
    )

    result = cli.download_symbols(
        ["RELIANCE", "BAD", "TCS"],
        "2025-01-01",
        "2025-01-02",
        str(tmp_path),
    )

    assert result["RELIANCE"] == "SUCCESS"
    assert result["BAD"] == "FAILED"
    assert result["TCS"] == "SUCCESS"

    assert (tmp_path / "RELIANCE.csv").exists()
    assert (tmp_path / "TCS.csv").exists()

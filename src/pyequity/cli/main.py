
"""Command-line interface for PyEquity."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from pyequity.api import stocks


# ---------------------------------------------------------
# 1. DOWNLOAD: Single and multiple company data
# ---------------------------------------------------------

def download_symbols(
    symbols,
    start,
    end,
    output_dir="data",
    source="auto",
):
    """Download historical data for one or more stock symbols."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for symbol in symbols:
        symbol = symbol.strip().upper()

        if not symbol:
            continue

        print("\nDownloading {}...".format(symbol))

        try:
            # Reuse the existing PyEquity API.
            df = stocks.get_history(
                symbol,
                start,
                end,
                source=source,
            )

            if df.empty:
                print("{}: No data available.".format(symbol))
                results[symbol] = "EMPTY"
                continue

            output_file = output_dir / "{}.csv".format(symbol)

            df.to_csv(output_file, index=False)

            print("Source: {}".format(df.attrs.get("source", "Unknown")))
            print("Records fetched: {}".format(len(df)))
            print("Saved to: {}".format(output_file))

            results[symbol] = "SUCCESS"

        except Exception as exc:
            print(
                "{}: Download failed: {}".format(symbol, exc),
                file=sys.stderr,
            )
            results[symbol] = "FAILED"

    successful = list(results.values()).count("SUCCESS")
    failed = list(results.values()).count("FAILED")
    empty = list(results.values()).count("EMPTY")

    print("\n========== DOWNLOAD SUMMARY ==========")
    print("Total companies: {}".format(len(results)))
    print("Successful: {}".format(successful))
    print("Empty results: {}".format(empty))
    print("Failed: {}".format(failed))
    print("======================================")

    return results


# ---------------------------------------------------------
# 2. EXPORT: CSV, JSON and Excel
# ---------------------------------------------------------

def export_file(input_file, output_format, output_file=None):
    """Export a downloaded dataset into another format."""

    input_path = Path(input_file)

    if not input_path.exists():
        raise FileNotFoundError(
            "Input file not found: {}".format(input_path)
        )

    extension = input_path.suffix.lower()

    if extension == ".csv":
        df = pd.read_csv(input_path)

    elif extension in (".json", ".jsonl"):
        df = pd.read_json(
            input_path,
            lines=(extension == ".jsonl"),
        )

    elif extension in (".xlsx", ".xls"):
        df = pd.read_excel(input_path)

    else:
        raise ValueError(
            "Supported input formats: CSV, JSON and Excel."
        )

    extensions = {
        "csv": ".csv",
        "json": ".json",
        "excel": ".xlsx",
    }

    if output_format not in extensions:
        raise ValueError(
            "Choose csv, json or excel."
        )

    if output_file:
        destination = Path(output_file)
    else:
        destination = input_path.with_suffix(
            extensions[output_format]
        )

    destination.parent.mkdir(parents=True, exist_ok=True)

    if output_format == "csv":
        df.to_csv(destination, index=False)

    elif output_format == "json":
        df.to_json(
            destination,
            orient="records",
            date_format="iso",
            indent=2,
        )

    elif output_format == "excel":
        try:
            df.to_excel(
                destination,
                index=False,
                engine="openpyxl",
            )
        except ImportError as exc:
            raise ImportError(
                "Excel export requires openpyxl. "
                "Install it using: pip install openpyxl"
            ) from exc

    print("Export successful!")
    print("Saved to: {}".format(destination))

    return destination


# ---------------------------------------------------------
# 3. ANALYZE: Historical stock price statistics
# ---------------------------------------------------------

def analyze_frame(df):
    """Calculate basic statistics from historical stock prices."""

    if "close" not in df.columns:
        raise ValueError(
            "The dataset must contain a 'close' column."
        )

    close = pd.to_numeric(
        df["close"],
        errors="coerce",
    ).dropna()

    if close.empty:
        raise ValueError(
            "No valid closing prices found."
        )

    first_close = float(close.iloc[0])
    last_close = float(close.iloc[-1])

    absolute_change = last_close - first_close

    percentage_change = (
        absolute_change / first_close * 100
        if first_close != 0
        else float("nan")
    )

    daily_returns = close.pct_change().dropna() * 100

    return {
        "records": len(close),
        "average_close": close.mean(),
        "highest_close": close.max(),
        "lowest_close": close.min(),
        "first_close": first_close,
        "last_close": last_close,
        "absolute_change": absolute_change,
        "percentage_change": percentage_change,
        "average_daily_return": (
            daily_returns.mean()
            if not daily_returns.empty
            else float("nan")
        ),
    }


def print_analysis(summary):
    """Display the analysis report in the terminal."""

    print("\n========== STOCK ANALYSIS ==========")

    print("Records analyzed: {}".format(summary["records"]))

    print(
        "Average close: {:.2f}".format(
            summary["average_close"]
        )
    )

    print(
        "Highest close: {:.2f}".format(
            summary["highest_close"]
        )
    )

    print(
        "Lowest close: {:.2f}".format(
            summary["lowest_close"]
        )
    )

    print(
        "First close: {:.2f}".format(
            summary["first_close"]
        )
    )

    print(
        "Last close: {:.2f}".format(
            summary["last_close"]
        )
    )

    print(
        "Absolute change: {:.2f}".format(
            summary["absolute_change"]
        )
    )

    print(
        "Period change: {:.2f}%".format(
            summary["percentage_change"]
        )
    )

    print(
        "Average daily return: {:.2f}%".format(
            summary["average_daily_return"]
        )
    )

    print("====================================")


# ---------------------------------------------------------
# 4. GRAPH: Save a historical price chart as PNG
# ---------------------------------------------------------

def create_price_chart(df, output_file):
    """Generate a closing-price graph using Matplotlib."""

    try:
        import matplotlib.pyplot as plt

    except ImportError as exc:
        raise ImportError(
            "Chart generation requires matplotlib. "
            "Install it using: pip install matplotlib"
        ) from exc

    if "close" not in df.columns:
        raise ValueError(
            "The dataset must contain a 'close' column."
        )

    prices = pd.to_numeric(
        df["close"],
        errors="coerce",
    )

    if "date" in df.columns:
        dates = pd.to_datetime(
            df["date"],
            errors="coerce",
        )
    else:
        dates = pd.Series(
            range(len(df)),
            index=df.index,
        )

    valid = prices.notna() & dates.notna()

    if not valid.any():
        raise ValueError(
            "No valid price/date records available for plotting."
        )

    output_path = Path(output_file)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        dates[valid],
        prices[valid],
        linewidth=2,
        label="Closing Price",
    )

    ax.set_title("Historical Stock Closing Price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Closing Price")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
    )

    plt.close(fig)

    print("\nGraph saved to: {}".format(output_path))

    return output_path


# ---------------------------------------------------------
# 5. CLI COMMAND REGISTRATION
# ---------------------------------------------------------

def build_parser():

    parser = argparse.ArgumentParser(
        prog="pyequity",
        description="PyEquity command-line toolkit",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # DOWNLOAD COMMAND

    download = commands.add_parser(
        "download",
        help="Download historical stock data",
    )

    download.add_argument(
        "symbols",
        nargs="+",
        help="One or more stock symbols",
    )

    download.add_argument(
        "--start",
        required=True,
        help="Start date: YYYY-MM-DD",
    )

    download.add_argument(
        "--end",
        required=True,
        help="End date: YYYY-MM-DD",
    )

    download.add_argument(
        "--output-dir",
        default="data",
        help="Directory to save downloaded CSV files",
    )

    download.add_argument(
        "--source",
        choices=["auto", "nse", "bse"],
        default="auto",
        help="Select data source",
    )

    # EXPORT COMMAND

    export = commands.add_parser(
        "export",
        help="Export a dataset into another format",
    )

    export.add_argument(
        "input",
        help="Input file path",
    )

    export.add_argument(
        "--format",
        required=True,
        choices=["csv", "json", "excel"],
        help="Output format",
    )

    export.add_argument(
        "--output",
        help="Optional output file path",
    )

    # ANALYZE COMMAND

    analyze = commands.add_parser(
        "analyze",
        help="Analyze historical stock prices",
    )

    analyze.add_argument(
        "input",
        help="Input CSV file",
    )

    analyze.add_argument(
        "--plot",
        nargs="?",
        const="",
        default=None,
        help="Generate a PNG chart, optionally specifying its path",
    )

    return parser


# ---------------------------------------------------------
# 6. MAIN ENTRY POINT
# ---------------------------------------------------------

def main(argv=None):

    parser = build_parser()
    args = parser.parse_args(argv)

    try:

        if args.command == "download":

            results = download_symbols(
                args.symbols,
                args.start,
                args.end,
                args.output_dir,
                args.source,
            )

            if "FAILED" in results.values():
                return 1

            return 0

        elif args.command == "export":

            export_file(
                args.input,
                args.format,
                args.output,
            )

            return 0

        elif args.command == "analyze":

            df = pd.read_csv(args.input)

            summary = analyze_frame(df)

            print_analysis(summary)

            if args.plot is not None:

                if args.plot:
                    output_file = args.plot
                else:
                    input_path = Path(args.input)

                    output_file = input_path.with_name(
                        input_path.stem + "_analysis.png"
                    )

                create_price_chart(
                    df,
                    output_file,
                )

            return 0

    except Exception as exc:

        print(
            "Error: {}".format(exc),
            file=sys.stderr,
        )

        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

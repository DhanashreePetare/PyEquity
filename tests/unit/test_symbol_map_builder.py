
import subprocess
import sys
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "tools"
    / "build_symbol_map.py"
)


def create_source_files(tmp_path, bse_code):
    nse_file = tmp_path / "EQUITY_L.csv"
    bse_dir = tmp_path / "bse"
    bse_dir.mkdir()

    bse_file = bse_dir / "bhavcopy.csv"

    nse_file.write_text(
        "SYMBOL,SERIES,ISIN NUMBER\n"
        "RELIANCE,EQ,INE002A01018\n"
        "NEWSTOCK,EQ,INE999A01011\n",
        encoding="utf-8",
    )

    bse_file.write_text(
        "FinInstrmId,ISIN\n"
        f"{bse_code},INE002A01018\n"
        "543210,INE999A01011\n",
        encoding="utf-8",
    )

    return nse_file, bse_dir


def run_builder(tmp_path, nse_file, bse_dir):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(nse_file),
            str(bse_dir / "*.csv"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )


def test_builder_preserves_missing_mappings_and_adds_new_ones(tmp_path):
    nse_file, bse_dir = create_source_files(tmp_path, 500325)

    result = run_builder(tmp_path, nse_file, bse_dir)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Preserved" in result.stdout

    generated = (tmp_path / "generated_map.txt").read_text(
        encoding="utf-8"
    )

    assert '"RELIANCE": "500325"' in generated
    assert '"NEWSTOCK": "543210"' in generated
    assert "Successfully generated" in result.stdout


def test_builder_aborts_when_existing_mapping_changes(tmp_path):
    nse_file, bse_dir = create_source_files(tmp_path, 500326)

    result = run_builder(tmp_path, nse_file, bse_dir)

    assert result.returncode != 0
    assert "MISMATCH for RELIANCE" in result.stdout
    assert not (tmp_path / "generated_map.txt").exists()

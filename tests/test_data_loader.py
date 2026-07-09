"""
Tests for src/data_loader.py — NASA C-MAPSS FD001 data loading.

Uses synthetic in-memory data only.  Does NOT require the full NASA dataset.
"""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import load_fd001


# ---------------------------------------------------------------------------
# Helper: build a small synthetic C-MAPSS file in the standard format
# ---------------------------------------------------------------------------

def _make_fd001_file(rows: list[list]) -> str:
    """Write *rows* to a temp .txt file (whitespace-separated) and return its path.

    Each element of *rows* should be a list of 26 numeric values.
    """
    lines = [" ".join(str(v) for v in row) for row in rows]
    content = "\n".join(lines)

    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    )
    tmp.write(content)
    tmp.close()
    return tmp.name


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLoadFD001:
    """Happy-path and edge-case tests for load_fd001()."""

    def test_loads_valid_data(self):
        """A valid 26-column file should load without error."""
        rows = [
            [1, 1, 10, 0.25, 100, 518.67, 641.82, 1589.70, 1400.60, 14.62,
             21.61, 554.36, 2388.06, 9046.19, 1.30, 47.47, 521.66, 2388.02,
             8138.62, 8.4195, 0.03, 392, 2388, 100.00, 39.06, 23.4190],
            [1, 2, 10, 0.25, 100, 518.67, 642.15, 1591.82, 1403.14, 14.62,
             21.61, 554.26, 2388.08, 9051.73, 1.30, 47.49, 522.02, 2388.07,
             8131.49, 8.4318, 0.03, 392, 2388, 100.00, 39.00, 23.4236],
        ]
        path = _make_fd001_file(rows)

        df = load_fd001(path)

        assert df.shape == (2, 26)
        assert list(df.columns[:5]) == [
            "unit_number",
            "time_in_cycles",
            "op_setting_1",
            "op_setting_2",
            "op_setting_3",
        ]
        assert df.columns[-1] == "sensor_21"

    def test_handles_trailing_whitespace_column(self):
        """Trailing empty column after the last sensor should be dropped."""
        rows = []
        for i in range(1, 4):
            row = [1, i, 10, 0.25, 100] + [518.67 + i * 0.1] * 21
            rows.append(row)

        # Append an extra trailing space to every line (simulates trailing col)
        lines = [" ".join(str(v) for v in row) + " " for row in rows]
        content = "\n".join(lines)

        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        )
        tmp.write(content)
        tmp.close()

        df = load_fd001(tmp.name)
        assert df.shape == (3, 26)

    def test_file_not_found(self):
        """load_fd001 should raise FileNotFoundError for a missing file."""
        with pytest.raises(FileNotFoundError):
            load_fd001("/nonexistent/path/FD001_missing.txt")

    def test_wrong_column_count(self):
        """A file with fewer than 26 columns should raise ValueError."""
        rows = [[1, 2, 3]]  # only 3 columns
        path = _make_fd001_file(rows)

        with pytest.raises(ValueError, match="Expected 26"):
            load_fd001(path)

    def test_all_columns_numeric(self):
        """Every column should have numeric dtype after loading."""
        rows = [
            [1, 1, 10, 0.25, 100]
            + [518.67, 641.82, 1589.70, 1400.60, 14.62,
               21.61, 554.36, 2388.06, 9046.19, 1.30,
               47.47, 521.66, 2388.02, 8138.62, 8.4195,
               0.03, 392, 2388, 100.00, 39.06, 23.4190],
        ]
        path = _make_fd001_file(rows)

        df = load_fd001(path)
        for col in df.columns:
            assert pd.api.types.is_numeric_dtype(
                df[col]
            ), f"Column {col} is not numeric"
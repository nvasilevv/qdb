"""Property-based tests: arbitrary frames survive write/append/read unchanged."""

import numpy as np
import pandas as pd
import pandas.testing
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.pandas import column, data_frames, range_indexes

import qdb
from qdb import LibraryOptions

frames = data_frames(
    columns=[
        column("i", dtype=np.int64),
        column("f", dtype=np.float64),
        column("b", dtype=bool),
        column("s", elements=st.text(max_size=8)),
    ],
    index=range_indexes(min_size=0, max_size=40),
)

settings.register_profile("ci", max_examples=60, deadline=None)
settings.load_profile("ci")


def _lib(rows, cols):
    ac = qdb.Arctic("mem://")
    return ac.create_library("p", LibraryOptions(rows_per_segment=rows, columns_per_segment=cols))


def _normalize_strings(df):
    # Whether strings come back as object or str dtype depends on the pandas version.
    return df.astype({"s": object}) if "s" in df else df


@given(df=frames, rows=st.integers(1, 7), cols=st.integers(1, 4))
@settings(suppress_health_check=[HealthCheck.too_slow])
def test_write_read_round_trip(df, rows, cols):
    lib = _lib(rows, cols)
    lib.write("sym", df)
    pandas.testing.assert_frame_equal(
        _normalize_strings(lib.read("sym").data), _normalize_strings(df), check_index_type=False
    )


@given(
    parts=st.lists(frames, min_size=1, max_size=4),
    rows=st.integers(1, 7),
    start=st.integers(-50, 50),
    end=st.integers(-50, 50),
)
@settings(suppress_health_check=[HealthCheck.too_slow])
def test_appends_and_row_ranges(parts, rows, start, end):
    lib = _lib(rows, 2)
    for part in parts:
        lib.append("sym", part.reset_index(drop=True))
    expected = pd.concat(parts, ignore_index=True)
    pandas.testing.assert_frame_equal(
        _normalize_strings(lib.read("sym").data),
        _normalize_strings(expected),
        check_index_type=False,
    )
    pandas.testing.assert_frame_equal(
        _normalize_strings(lib.read("sym", row_range=(start, end)).data),
        _normalize_strings(expected.iloc[start:end]),
        check_index_type=False,
    )

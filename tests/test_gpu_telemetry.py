import pytest

from benchmarks.thermal import parse


@pytest.mark.parametrize("value,expected", [("72", 72), ("44.00", 44), ("43.20", 43.2)])
def test_temperature_formats(value, expected):
    row = parse(f"{value}, 6.74, 210, Not Active, Active")
    assert row == {
        "temp_c": expected,
        "gpu_w": 6.74,
        "sm_mhz": 210,
        "sw_slowdown": False,
        "hw_slowdown": True,
    }
    assert type(row["temp_c"]) is type(expected)


@pytest.mark.parametrize("columns", ["N/A, 7.15", "43, N/A", "nan, 7.15", "43, inf", "43, 12, 15"])
def test_invalid_sensors(columns):
    assert parse(columns + ", 210, Active, Not Active") is None

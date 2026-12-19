import pytest

from lab_rehearsal.protocol_dag import parse_chem_temperature_c


@pytest.mark.parametrize(
    "text, expected",
    [
        ("heat to 100 C", 100.0),
        ("heat to 100 °C", 100.0),
        ("warm to 10 C", 10.0),
        ("stir at 50 C for 1 h", 50.0),
        ("cool to 0 C", 0.0),
        ("cool to 0 °C", 0.0),
        ("ice-cooled", 0.0),
        ("on ice", 0.0),
        ("dry ice/acetone", -78.0),
        ("cool to -78 C", -78.0),
        ("cool to -780 C", -780.0),
        ("RT", 25.0),
        ("reflux at 110 c", 110.0),
    ],
)
def test_parse_chem_temperature_c(text, expected):
    assert parse_chem_temperature_c(text) == expected

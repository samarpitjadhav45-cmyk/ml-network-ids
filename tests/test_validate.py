import io

import pytest

from src.config import COLUMNS, FEATURE_COLUMNS, TEST_FILE
from src.validate import load_flows

ROW = TEST_FILE.read_text().splitlines()[0]  # one real 43-column row


def upload(text):
    return io.BytesIO(text.encode())


@pytest.mark.parametrize("columns", [41, 42, 43])
def test_headerless_file_is_accepted(columns):
    df = load_flows(upload(",".join(ROW.split(",")[:columns])))
    assert list(df.columns) == COLUMNS[:columns]
    assert len(df) == 1


def test_file_with_header_is_accepted():
    df = load_flows(upload(",".join(COLUMNS) + "\n" + ROW))
    assert len(df) == 1


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty"),
        ("a,b,c\n1,2,3", "columns"),
        (",".join(FEATURE_COLUMNS), "no data rows"),
        ("protocol_type,service\ntcp,http", "Missing"),
        (ROW.replace("0,tcp", "abc,tcp", 1), "duration"),
        (ROW.replace("0,tcp", "-5,tcp", 1), "duration"),
        (ROW.replace("0,tcp", "inf,tcp", 1), "duration"),
        (ROW.replace(",tcp,", ",,", 1), "protocol_type"),
        (ROW + "\n" + ROW + ",extra,extra", "readable"),
    ],
)
def test_bad_file_gives_clear_error(text, message):
    with pytest.raises(ValueError, match=message):
        load_flows(upload(text))

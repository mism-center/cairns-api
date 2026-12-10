from __future__ import annotations

import pytest

from search.sources import tooldb


@pytest.mark.parametrize(
    ("versions", "expected"),
    [
        (["v2.99.2", "v2.99.1", "v2.99.0", "v2.0", "v1.0"], "v2.99.2"),
        (["1.4.2", "1.3.0"], "1.4.2"),
        (["0.9", "1.2", "1.10"], "1.10"),
        ("2.3.1", "2.3.1"),
        ([], None),
    ],
)
def test_version_is_the_highest_listed(versions, expected):
    record = tooldb.to_search_record({"_id": "x", "name": "X", "softwareVersion": versions})
    assert record.version == expected

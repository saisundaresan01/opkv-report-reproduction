import pytest

from opkv_reproduction.batch_tables import pad_page_rows


def test_ragged_rows_include_empty_and_partial_pages():
    tables, masks = pad_page_rows(
        [([7, 2], [True, False, False, True]), ([], []), ([0], [True, False])], 2
    )
    assert tables == [[7, 2], [0, 0], [0, 0]]
    assert masks == [
        [True, False, False, True],
        [False] * 4,
        [True, False, False, False],
    ]
    assert pad_page_rows([([], []), ([], [])], 16) == ([[], []], [[], []])
    with pytest.raises(ValueError):
        pad_page_rows([([0], [True])], 2)

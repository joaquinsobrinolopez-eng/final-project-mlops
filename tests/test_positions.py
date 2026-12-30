"""Tests of the position preprocessing."""

import pandas as pd
import pytest

from krk.positions import canonicalize, parse_square


def test_parse_square():
    assert parse_square("a1") == (1, 1)
    assert parse_square("H8") == (8, 8)


@pytest.mark.parametrize("text", ["", "a", "i1", "a9", "e44"])
def test_parse_square_rejects_invalid(text):
    with pytest.raises(ValueError):
        parse_square(text)


def test_canonicalize_mirrors_the_board():
    result = canonicalize(parse_square("h1"), parse_square("d3"), parse_square("d5"))
    assert result == [parse_square("a1"), parse_square("e3"), parse_square("e5")]


def test_dataset_is_already_canonical():
    cols = ["wk_file", "wk_rank", "wr_file", "wr_rank", "bk_file", "bk_rank", "outcome"]
    df = pd.read_csv("data/krkopt.data", header=None, names=cols)
    for row in df.itertuples():
        squares = [
            parse_square(f"{row.wk_file}{row.wk_rank}"),
            parse_square(f"{row.wr_file}{row.wr_rank}"),
            parse_square(f"{row.bk_file}{row.bk_rank}"),
        ]
        assert canonicalize(*squares) == squares
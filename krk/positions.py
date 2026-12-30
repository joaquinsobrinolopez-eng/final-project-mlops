"""Chess positions: parsing and symmetry reduction."""


def parse_square(text):
    """Convert 'e4' into (5, 4)."""
    text = text.strip().lower()
    if len(text) != 2 or text[0] not in "abcdefgh" or text[1] not in "12345678":
        raise ValueError(f"Invalid square: {text!r}")
    return ord(text[0]) - ord("a") + 1, int(text[1])


def canonicalize(wk, wr, bk):
    """Return the symmetric position that is stored in the dataset."""
    squares = [wk, wr, bk]
    if wk[0] > 4:  # left-right mirror
        squares = [(9 - file, rank) for file, rank in squares]
    if wk[1] > 4:  # top-bottom mirror
        squares = [(file, 9 - rank) for file, rank in squares]

    wk, wr, bk = squares
    for file, rank in (wk, bk, wr):  # diagonal mirror
        if file != rank:
            if rank > file:
                squares = [(r, f) for f, r in squares]
            break
    return squares
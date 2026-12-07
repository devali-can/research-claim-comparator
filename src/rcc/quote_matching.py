def match_quote(block_text: str, quote: str) -> tuple[str, int, int, str, float] | None:
    """Find a stripped quote, allowing a newline-to-space fuzzy fallback."""
    if not quote or not quote.strip():
        raise ValueError("quote cannot be empty or whitespace only")
    quote = quote.strip()

    start = block_text.find(quote)
    if start == -1:
        search_text = block_text.replace("\n", " ")
        start = search_text.find(quote)
        if start == -1:
            return None
    end = start + len(quote)

    matched_text = block_text[start:end]

    if matched_text == quote:
        return matched_text, start, end, "exact", 1.0

    same_chars = len(quote) - matched_text.count("\n")
    score = same_chars / len(quote)

    return matched_text, start, end, "fuzzy", score



from email.utils import quote


def match_quote(block_text: str, quote:str) -> tuple[str, int, int, str, float]:
    quote = quote.strip()# avoid whitaspace issues
    if quote is None or len(quote) == 0:
        raise ValueError("quote cannot be empty or whitespace only")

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
    



block = "Model\nbaşarılı. Model başarılı"

assert match_quote(block, "Model başarılı") == (
    "Model başarılı", 16, 30, "exact", 1.0
)
"""Tokenizer tamamlandığında örnek girdileri ve token çıktılarını gösterir."""

from rcc.bm25 import tokenize_for_bm25


def main() -> None:
    examples = [
        "Hits@10",
        "bge-reranker-large",
        "MultiHop-RAG",
        "Türkçe metinlerde büyük ve küçük harfler, noktalama işaretleri ve model adları.",
    ]
    for text in examples:
        print(f"Metin: {text}")
        tokens = tokenize_for_bm25(text)
        print(f"Token'lar: {tokens}\n")


if __name__ == "__main__":
    main()

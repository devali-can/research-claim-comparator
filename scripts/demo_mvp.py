"""E5-small ve mMiniLM ile yerel, varsayılan olarak çevrimdışı kanıt getirme demosu."""

import argparse
import html
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from rcc.ablation import atomic_write


ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_REFERENCE = ROOT / "reports/hybrid-retrieval-reference.json"
DEFAULT_CORPUS = ROOT / "artifacts/full-paper-thinking-false/results.json"


@contextmanager
def model_access(allow_online=False):
    """Varsayılan yolda ortamı model importundan önce ayarlar ve bağlantıları engeller."""
    if allow_online:
        yield
        return

    def forbidden(*args, **kwargs):
        raise RuntimeError("Çevrimdışı MVP demosunda ağ erişimi yasak.")

    with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}), \
         patch("socket.socket.connect", forbidden), patch("socket.socket.connect_ex", forbidden), \
         patch("socket.create_connection", forbidden):
        yield


def load_embed_fns(max_length, allow_online=False):
    """Üretim embedder'ını küçük CPU batch'leriyle kurar; pasaj/sorgu fonksiyonlarını verir."""
    from transformers import AutoModel, AutoTokenizer
    from rcc.local_embeddings import LocalEmbedder, LocalEmbeddingConfig

    config = LocalEmbeddingConfig(model_name=EMBEDDING_MODEL, max_length=max_length, batch_size=4)
    options = {"local_files_only": not allow_online, "cache_dir": os.environ.get("TRANSFORMERS_CACHE")}
    embedder = LocalEmbedder(
        config, model=AutoModel.from_pretrained(config.model_name, **options),
        tokenizer=AutoTokenizer.from_pretrained(config.model_name, **options),
    )
    return embedder.embed_passages, embedder.embed_queries


def load_score_fn(max_length, allow_online=False):
    """Üretim cross-encoder'ını aynı uzunluk sınırı ve batch=4 ile kurar."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from rcc.local_reranker import LocalReranker, LocalRerankerConfig

    config = LocalRerankerConfig(model_name=RERANKER_MODEL, max_length=max_length, batch_size=4)
    options = {"local_files_only": not allow_online, "cache_dir": os.environ.get("TRANSFORMERS_CACHE")}
    reranker = LocalReranker(
        config, model=AutoModelForSequenceClassification.from_pretrained(config.model_name, **options),
        tokenizer=AutoTokenizer.from_pretrained(config.model_name, **options),
    )
    return reranker.score_pairs


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} pozitif bir tam sayı olmalıdır.")


def _load_inputs(reference_path, corpus_path, case_id, query):
    """Kaynak metinleri değiştirmeden claim'leri ve seçili sorgunun gold kümesini okur."""
    reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in reference["cases"]}
    if query is None:
        if case_id not in cases:
            raise ValueError(f"Geçersiz --case-id: {case_id!r}. Mevcut ID'ler: {', '.join(cases)}")
        selected = cases[case_id]
        query = selected["query"]
        gold = {item["claim_id"] for item in selected["relevant"]}
        if not gold:
            raise ValueError("Referans vakanın gold kümesi boş olamaz.")
    else:
        case_id, gold = None, None
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query boş olmayan bir str olmalıdır.")
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    claims = [item["claim"] for block in corpus["blocks"].values() for item in block["claims"]]
    ids = [claim["id"] for claim in claims]
    if (not ids or len(set(ids)) != len(ids) or ids != reference["claim_ids_in_order"]
            or len(ids) != reference["parameters"]["claim_count"]):
        raise ValueError("Korpus claim sayısı veya sırası referansla uyuşmuyor.")
    if any(not isinstance(c["text"], str) or not c["text"].strip() for c in claims):
        raise ValueError("Her claim boş olmayan metin içermeli.")
    if gold is not None and not gold <= set(ids):
        raise ValueError("Gold kimlikleri korpusta bulunamadı.")
    return claims, case_id, query, gold


def run_mvp_demo(
    *, case_id="D05", query=None, top_k=5, rerank_top_k=25, max_length=512,
    output="artifacts/demo_mvp_report.md", allow_online=False,
    embed_fns=None, score_fn=None, reference_path=DEFAULT_REFERENCE, corpus_path=DEFAULT_CORPUS,
):
    """Canlı tam dense sıralama ve ortak reranking'i çalıştırır; sonucu ve Markdown raporunu üretir.

    embed_fns sırasıyla (pasaj_embed_fn, sorgu_embed_fn) çiftidir. Enjekte edilen
    fonksiyonlar model yüklemesini atlar; bütün girdiler yüklemeden önce doğrulanır.
    """
    for name, value in (("top_k", top_k), ("rerank_top_k", rerank_top_k), ("max_length", max_length)):
        _positive_int(value, name)
    if embed_fns is not None and (
        not isinstance(embed_fns, (tuple, list)) or len(embed_fns) != 2
        or not all(callable(fn) for fn in embed_fns)
    ):
        raise ValueError("embed_fns, (pasaj, sorgu) fonksiyon çifti olmalı.")
    if score_fn is not None and not callable(score_fn):
        raise ValueError("score_fn çağrılabilir olmalı.")
    output_path = Path(output).resolve()
    if output_path in {Path(reference_path).resolve(), Path(corpus_path).resolve(), (ROOT / "README.md").resolve()}:
        raise ValueError("Çıktı girdilerin veya README.md dosyasının üzerine yazamaz.")
    claims, case_id, query, gold = _load_inputs(reference_path, corpus_path, case_id, query)
    texts = {claim["id"]: claim["text"] for claim in claims}
    claim_ids = list(texts)
    timings = {"model_loading_ms": 0.0}

    with model_access(allow_online):
        # Ağ engeli ve offline ortamı, ağır modüllerin importundan önce kurulmuştur.
        import torch
        from rcc.retrieval import rank_claims
        from rcc.local_reranker import rerank_candidates

        previous_threads = torch.get_num_threads()
        real_models = embed_fns is None or score_fn is None
        try:
            if real_models:
                torch.set_num_threads(4)
            if embed_fns is None:
                started = perf_counter()
                embed_fns = load_embed_fns(max_length, allow_online)
                timings["model_loading_ms"] += (perf_counter() - started) * 1000
            if score_fn is None:
                started = perf_counter()
                score_fn = load_score_fn(max_length, allow_online)
                timings["model_loading_ms"] += (perf_counter() - started) * 1000
            passage_embed_fn, query_embed_fn = embed_fns
            started = perf_counter()
            corpus_embeddings = passage_embed_fn(list(texts.values()))
            timings["corpus_embedding_ms"] = (perf_counter() - started) * 1000
            started = perf_counter()
            dense = rank_claims(query_embed_fn([query]), corpus_embeddings, claim_ids, top_k=len(claims))
            timings["stage1_query_ms"] = (perf_counter() - started) * 1000
            scores = {}
            started = perf_counter()
            reranked = rerank_candidates(query, dense, texts, top_k=rerank_top_k, score_fn=score_fn, scores_out=scores)
            timings["reranking_ms"] = (perf_counter() - started) * 1000
        finally:
            if real_models:
                torch.set_num_threads(previous_threads)

    old_positions = {cid: position for position, (cid, _) in enumerate(dense, 1)}
    by_id = {claim["id"]: claim for claim in claims}

    def collect(ranking):
        rows = []
        for new_rank, (cid, dense_score) in enumerate(ranking[:top_k], 1):
            claim = by_id[cid]
            # İlk doğrulanmamış alıntıyı atla; yalnızca doğrulanmış kaynak göster.
            evidence = next((e for e in claim["evidence"] if e.get("quote_verified") is True and e.get("quote")), None)
            if evidence is None:
                raise ValueError(f"Doğrulanmış kaynak kanıtı bulunamadı: {cid}")
            old_rank = old_positions[cid]
            rows.append({
                "claim_id": cid, "new_rank": new_rank, "old_rank": old_rank,
                "rank_change": old_rank - new_rank, "dense_score": dense_score,
                "rerank_score": scores.get(cid), "gold": cid in gold if gold is not None else None,
                "text": claim["text"], "evidence": {
                    "page": evidence["page"], "section_path": list(evidence["section_path"]), "quote": evidence["quote"],
                },
            })
        return rows

    metrics = None
    if gold is not None:
        metrics = {}
        for k in (3, 5):
            before = len({cid for cid, _ in dense[:k]} & gold) / len(gold)
            after = len({cid for cid, _ in reranked[:k]} & gold) / len(gold)
            metrics[str(k)] = {"before": before, "after": after, "delta": after - before}
    result = {
        "case_id": case_id, "query": query, "offline": not allow_online, "evren_api_calls": 0,
        "embedding_model": EMBEDDING_MODEL, "reranker_model": RERANKER_MODEL,
        "top_k": top_k, "rerank_top_k": rerank_top_k, "scored_count": min(rerank_top_k, len(claims)),
        "claim_count": len(claims), "max_length": max_length, "timings_ms": timings,
        "before": collect(dense), "after": collect(reranked), "recall": metrics,
        "output": str(output_path),
    }
    atomic_write(output_path, render_markdown(result))
    return result


def _tag(row):
    return row["claim_id"] + (" [GOLD]" if row["gold"] else "")


def _movement(row):
    return f"{row['old_rank']} -> {row['new_rank']} ({row['rank_change']:+d})"


def _cell(value):
    # Kaynak veya özel sorgudaki ayraçlar Markdown tablosunu bölmesin.
    return html.escape(str(value), quote=False).replace("|", "\\|").replace("\n", "<br>")


def comparison_table(result):
    """Terminal ve Markdown için aynı önce/sonra tablosunu üretir."""
    lines = [
        f"| Sıra | Rerank Kapalı (e5-small) | Rerank@{result['rerank_top_k']} (e5-small + mmarco-mMiniLMv2) | Eski -> yeni (değişim) | Dense | Logit |",
        "|---:|---|---|---|---:|---:|",
    ]
    for before, after in zip(result["before"], result["after"]):
        logit = "puanlanmadı" if after["rerank_score"] is None else f"{after['rerank_score']:.4f}"
        left = f"{_tag(before)} (dense={before['dense_score']:.4f})"
        lines.append(f"| {after['new_rank']} | {_cell(left)} | {_cell(_tag(after))} | {_movement(after)} | {after['dense_score']:.4f} | {logit} |")
    return "\n".join(lines)


def _metric_lines(result):
    if result["recall"] is None:
        return ["Özel sorgu: gold referansı bulunmadığından Recall metrikleri hesaplanmadı."]
    return [f"R@{k}: {v['before']:.4f} -> {v['after']:.4f} ({v['delta']:+.4f})" for k, v in result["recall"].items()]


def render_markdown(result):
    """Sorguyu, ölçümleri ve tam kaynak alıntılarını sunuma hazır Markdown'a çevirir."""
    mode = "TAM ÇEVRİMDIŞI; ağ erişimi engelli" if result["offline"] else "Çevrimiçi model erişimine izin verildi"
    lines = [
        "# Yerel Retrieval + Reranking MVP Demosu", "",
        f"**Mod:** {mode}. EVREN isteği: {result['evren_api_calls']}.",
        f"**Vaka:** {result['case_id'] or 'özel sorgu'}; **korpus:** {result['claim_count']} claim.", "",
        "## Sorgu", "", html.escape(result["query"], quote=False), "",
        "## Sistem ve süreler", "",
        f"- Embedding: `{result['embedding_model']}`",
        f"- Reranker: `{result['reranker_model']}`",
        f"- max_length={result['max_length']}; nihai Top-K={result['top_k']}; puanlanan aday={result['scored_count']}.",
        "", "| Aşama | Süre (ms) |", "|---|---:|",
    ]
    for key, label in (("model_loading_ms", "Model yükleme"), ("corpus_embedding_ms", "Korpus embedding"),
                       ("stage1_query_ms", "1. aşama: sorgu embedding + tam sıralama"), ("reranking_ms", "2. aşama: reranking")):
        lines.append(f"| {label} | {result['timings_ms'][key]:.3f} |")
    lines += ["", "## Referans metrikleri", "", *_metric_lines(result), "", "## Önce / sonra Top-K karşılaştırması", "", comparison_table(result),
              "", "Dense ve logit sütunları ikinci aşamadaki adayın skorlarıdır. İlk rerank havuzunun dışındaki adayların logiti 'puanlanmadı' olarak gösterilir.",
              "", "## Top-K kaynak kanıtları", ""]
    for row in result["after"]:
        evidence = row["evidence"]
        lines += [f"### {row['new_rank']}. {_tag(row)} — {_movement(row)}", "", html.escape(row["text"], quote=False), "",
                  f"**Sayfa (page): {evidence['page']}**; **Bölüm:** {html.escape(' > '.join(evidence['section_path']), quote=False)}", ""]
        lines += ["> " + html.escape(line, quote=False) for line in evidence["quote"].splitlines()]
        lines.append("")
    lines += ["Gold işareti referansla alakalılığı gösterir. Bu demo comparator/LLM kararı üretmez.", ""]
    return "\n".join(lines)


def format_terminal(result):
    """Windows'ta da okunabilen sade durum, tablo ve kanıt dökümü verir."""
    mode = "TAM ÇEVRİMDIŞI (ağ engelli, yalnızca yerel önbellek)" if result["offline"] else "Çevrimiçi model erişimine izin verildi"
    lines = ["Yerel Retrieval + Reranking MVP", f"Durum: {mode}; EVREN isteği: 0",
             f"Vaka: {result['case_id'] or 'özel sorgu'} | Claim: {result['claim_count']} | max_length: {result['max_length']}",
             f"Sorgu: {result['query']}", "", "Süreler (ms):"]
    for key, label in (("model_loading_ms", "Model yükleme"), ("corpus_embedding_ms", "Korpus embedding"),
                       ("stage1_query_ms", "1. aşama sorgu + sıralama"), ("reranking_ms", "2. aşama reranking")):
        lines.append(f"  {label}: {result['timings_ms'][key]:.3f}")
    lines += ["", comparison_table(result), "", *_metric_lines(result), "", "Nihai Top-K kanıtlar:"]
    for row in result["after"]:
        evidence = row["evidence"]
        lines += [f"{row['new_rank']}. {_tag(row)} | {_movement(row)}", f"   Claim: {row['text']}",
                  f"   Sayfa: {evidence['page']} | Bölüm: {' > '.join(evidence['section_path'])}",
                  f"   Alıntı: {evidence['quote']}", ""]
    lines.append(f"Markdown raporu: {result['output']}")
    return "\n".join(lines)


def main(argv=None):
    # Türkçe metni Windows terminali veya yönlendirilmiş dosyada UTF-8 olarak koru.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", default="D05")
    parser.add_argument("--query", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rerank-top-k", type=int, default=25)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--output", default="artifacts/demo_mvp_report.md")
    parser.add_argument("--allow-online", action="store_true", default=False)
    args = parser.parse_args(argv)
    try:
        result = run_mvp_demo(**vars(args))
    except Exception as exc:
        print(f"Demo çalıştırılamadı: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(format_terminal(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

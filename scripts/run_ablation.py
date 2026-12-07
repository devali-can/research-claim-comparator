"""Yerel retrieval/reranking ablation'ını kayıtlı EVREN sıralarıyla, ağsız çalıştırır."""

import argparse
import os
import platform
import sys
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from rcc.ablation import (
    file_sha256, load_frozen_inputs, load_replay, measure_method, read_runs,
    render_table, update_readme, write_runs,
)


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def offline_only():
    """Hem model indirmesini hem de EVREN dahil bütün dış bağlantıları engeller."""
    def forbidden(*args, **kwargs):
        raise RuntimeError("Ablation sırasında ağ erişimi yasak.")

    with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}), \
         patch("socket.socket.connect", forbidden), patch("socket.socket.connect_ex", forbidden), \
         patch("socket.create_connection", forbidden):
        yield


def load_embedder():
    """Yalnızca önbellekteki E5-small dosyalarını üretim embedder'ına enjekte eder."""
    from transformers import AutoModel, AutoTokenizer
    from rcc.local_embeddings import LocalEmbedder, LocalEmbeddingConfig

    # Küçük batch, sınırlı Windows belleğinde FP32 ve 512 token sınırını korur.
    config = LocalEmbeddingConfig(max_length=512, batch_size=4)
    options = {"local_files_only": True, "cache_dir": os.environ.get("TRANSFORMERS_CACHE")}
    return LocalEmbedder(
        config, tokenizer=AutoTokenizer.from_pretrained(config.model_name, **options),
        model=AutoModel.from_pretrained(config.model_name, **options),
    )


def load_reranker():
    """Yalnızca önbellekteki cross-encoder dosyalarını üretim reranker'ına enjekte eder."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from rcc.local_reranker import LocalReranker, LocalRerankerConfig

    config = LocalRerankerConfig(max_length=512, batch_size=4)
    options = {"local_files_only": True, "cache_dir": os.environ.get("TRANSFORMERS_CACHE")}
    return LocalReranker(
        config, tokenizer=AutoTokenizer.from_pretrained(config.model_name, **options),
        model=AutoModelForSequenceClassification.from_pretrained(config.model_name, **options),
    )


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Değer pozitif tam sayı olmalı.")
    return number


def run(args):
    """Aynı dondurulmuş girdiler üzerinde yöntemleri ölçer; üretim ayarlarını değiştirmez."""
    reference, claims, hashes = load_frozen_inputs(args.reference, args.corpus, args.evren_replay)
    ids = [claim["id"] for claim in claims]
    texts = {claim["id"]: claim["text"] for claim in claims}
    if len(ids) != 123 or len(reference["cases"]) != 8:
        raise ValueError("Bu çalışma dondurulmuş 8 vaka ve 123 claim kullanır.")
    evren, evren_info = load_replay(args.evren_replay, "evren", reference, ids, hashes)
    base = load_replay(args.base_replay, "local", reference, ids, hashes, optional=True)
    skipped = [] if base else ["dense_e5_base: tam full_ranking kaydı yok; model yüklenmedi"]
    if skipped:
        print(skipped[0], flush=True)
    candidate_k = len(ids) if args.rrf_candidate_k is None else min(args.rrf_candidate_k, len(ids))
    if candidate_k < min(50, len(ids)):
        raise ValueError("rrf_candidate_k, R@50 için en az 50 olmalı.")

    # Ağ engeli kurulduktan sonra model kütüphaneleri içe aktarılır.
    import torch
    from rcc.bm25 import build_bm25_index, rank_bm25
    from rcc.hybrid import reciprocal_rank_fusion
    from rcc.retrieval import rank_claims

    torch.set_num_threads(args.torch_threads)
    started = perf_counter()
    bm25_index = build_bm25_index(list(texts.values()))
    index_ms = (perf_counter() - started) * 1000
    print("Yerel E5-small önbellekten yükleniyor (max_length=512).", flush=True)
    started = perf_counter()
    embedder = load_embedder()
    embedder_load_ms = (perf_counter() - started) * 1000
    print("E5-small yüklendi; 123 claim küçük batch'lerle encode ediliyor.", flush=True)
    embedder.embed_passages([claims[0]["text"]])  # Korpus hazırlığının ilk forward ısınması.
    started = perf_counter()
    corpus_embeddings = embedder.embed_passages(list(texts.values()))
    corpus_ms = (perf_counter() - started) * 1000
    local_info = {
        **asdict(embedder.config), "revision": getattr(embedder.model.config, "_commit_hash", None),
    }
    production_paths = [
        "src/rcc/bm25.py", "src/rcc/hybrid.py", "src/rcc/retrieval.py",
        "src/rcc/local_embeddings.py", "src/rcc/local_reranker.py",
        "src/rcc/ablation.py", "scripts/run_ablation.py", "scripts/render_ablation_table.py",
    ]
    common = {
        **hashes, "schema_version": "1.0", "skipped_methods": skipped,
        "python_version": platform.python_version(), "torch_version": str(torch.__version__),
        "transformers_version": version("transformers"), "torch_num_threads": torch.get_num_threads(),
        "platform": platform.platform(), "network_policy": "blocked; local_files_only=True",
        "production_sha256": {p: file_sha256(ROOT / p) for p in production_paths},
        "bm25_tail_policy": "positive scores only; zero-score claims omitted; missing rank=null",
    }

    def lexical(case):
        return rank_bm25(case["query"], bm25_index, ids, top_k=len(ids))

    def dense(case):
        return rank_claims(embedder.embed_queries([case["query"]]), corpus_embeddings, ids, top_k=len(ids))

    def replay(case):
        return list(evren[case["id"]])

    def hybrid(stage1):
        def rank(case):
            # Sıfır BM25 skorları RRF'ye sıra katkısı vermez; dense havuzu tamdır.
            dense_ids = [cid for cid, _ in stage1(case)[:candidate_k]]
            lexical_ids = [cid for cid, _ in lexical(case)[:candidate_k]]
            return reciprocal_rank_fusion([dense_ids, lexical_ids], rank_constant=60)
        return rank

    hybrid_local, hybrid_evren = hybrid(dense), hybrid(replay)
    rows = []
    reranker = None

    def measure(name, stage1, source, embedding_info, *, rrf=False, rerank=False):
        nonlocal reranker
        preparation = {
            "bm25_index_ms": index_ms if rrf or name == "bm25" else 0.0,
            "shared_corpus_embedding_ms": corpus_ms if source == "live_cpu" and name != "bm25" else 0.0,
            "embedder_load_ms": embedder_load_ms if source == "live_cpu" and name != "bm25" else 0.0,
        }
        if rerank and reranker is None:
            print("Cross-encoder önbellekten yükleniyor (max_length=512).", flush=True)
            reranker = load_reranker()
        model_info = {"embedding": embedding_info}
        if name == "bm25" or rrf:
            model_info["lexical"] = {"method": "BM25", "k1": 1.2, "b": 0.75, "source": "live_cpu"}
        if rerank:
            model_info["reranker"] = {
                **asdict(reranker.config), "revision": getattr(reranker.model.config, "_commit_hash", None),
            }
        print(f"Ölçülüyor: {name} (1 ısınma + 8 vaka)", flush=True)
        row = measure_method(
            name, stage1, reference, texts,
            {**common, "stage1_source": source, "model_info": model_info,
             "rrf_k0": 60 if rrf else None, "rrf_candidate_k": candidate_k if rrf else None,
             "rerank_top_k": 25 if rerank else 0, "preparation_ms": preparation},
            score_fn=reranker.score_pairs if rerank else None,
        )
        rows.append(row)
        print(f"Tamamlandı: {name}; R@5={row['recall']['5']:.4f}, medyan={row['median_case_ms']:.3f} ms", flush=True)

    measure("bm25", lexical, "live_cpu", None)
    measure("dense_e5_small", dense, "live_cpu", local_info)
    if base:
        rankings, info = base
        measure("dense_e5_base", lambda case: list(rankings[case["id"]]), "saved_replay", info)
    measure("dense_evren", replay, "saved_replay", evren_info)
    measure("hybrid_rrf_e5_small", hybrid_local, "live_cpu", local_info, rrf=True)
    measure("hybrid_rrf_evren", hybrid_evren, "saved_replay", evren_info, rrf=True)
    measure("dense_e5_small_rerank25", dense, "live_cpu", local_info, rerank=True)
    measure("dense_evren_rerank25", replay, "saved_replay", evren_info, rerank=True)
    measure("hybrid_rrf_e5_small_rerank25", hybrid_local, "live_cpu", local_info, rrf=True, rerank=True)
    measure("hybrid_rrf_evren_rerank25", hybrid_evren, "saved_replay", evren_info, rrf=True, rerank=True)

    # Dosyalar bütün deneyler başarıyla tamamlandıktan sonra atomik olarak yenilenir.
    write_runs(args.output, rows, overwrite=args.overwrite)
    saved_rows = read_runs(args.output)
    if args.update_readme:
        update_readme(args.readme, saved_rows)
    print(render_table(saved_rows), flush=True)
    print(f"JSONL: {args.output}\nEVREN API isteği: 0", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "reports/hybrid-retrieval-reference.json")
    parser.add_argument("--corpus", type=Path, default=ROOT / "artifacts/full-paper-thinking-false/results.json")
    parser.add_argument("--evren-replay", type=Path, default=ROOT / "artifacts/eval_evren_vs_e5_small.json")
    parser.add_argument("--base-replay", type=Path, default=ROOT / "artifacts/eval_e5_base_512.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/ablation_runs.jsonl")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument("--rrf-candidate-k", type=positive_int, help="Varsayılan: bütün claim'ler; en az 50")
    parser.add_argument("--torch-threads", type=positive_int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", dest="overwrite", action="store_true", default=True)
    mode.add_argument("--append", dest="overwrite", action="store_false")
    args = parser.parse_args(argv)
    try:
        with offline_only():
            run(args)
    except Exception as exc:
        print(f"Ablation tamamlanamadı: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

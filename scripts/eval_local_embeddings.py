"""Sabit sekiz vakada Evren ve/veya yerel dense retrieval başarısını ölçer."""

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch

from rcc.contracts.claims import PaperClaim
from rcc.contracts.project import ResearchProject
from rcc.contracts.local_embeddings import LocalEmbbed as LocalEmbeddingConfig
from rcc.pipeline import resolve_embed_fn, resolve_embedding_model
from rcc.retrieval import rank_claims
# Kapalı benchmark model modülüne ihtiyaç duymaz.
from rcc.contracts.local_reranker import LocalRerankerConfig


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = ROOT / "reports/hybrid-retrieval-reference.json"
KS = (3, 5, 10)


def providers_arg(value):
    providers = [item.strip() for item in value.split(",")]
    if (not providers or len(providers) != len(set(providers))
            or any(item not in {"local", "evren"} for item in providers)):
        raise argparse.ArgumentTypeError("Sağlayıcılar: local, evren veya evren,local.")
    return providers


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Değer pozitif bir tam sayı olmalı.")
    return number


def nonnegative_int(value):
    # Sıfır reranking'i kapatır; negatif aday sayısı geçerli değildir.
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Değer negatif olmayan bir tam sayı olmalı.")
    return number


def load_reference(path):
    raw = path.read_bytes()
    reference = json.loads(raw)
    # Donmuş şemanın etiketlerini, girdi hash'lerini ve claim sırasını koru.
    if reference["schema_version"] != "1.0" or reference["parameters"]["ks"] != list(KS):
        raise ValueError("Desteklenmeyen referans şeması veya Recall K değerleri.")
    cases = reference["cases"]
    if len(cases) != 8 or len({case["id"] for case in cases}) != 8:
        raise ValueError("Referans sekiz benzersiz vaka içermeli.")
    documents, input_hashes = {}, {}
    for name, expected in reference["inputs"].items():
        # Referanstaki Windows yollarını diğer işletim sistemlerinde de çöz.
        relative = name.replace("\\", "/")
        content = (ROOT / relative).read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        if actual != expected:
            raise ValueError(f"Referans girdisi değişmiş: {name}")
        input_hashes[relative] = actual
        documents[relative] = json.loads(content)
    project = ResearchProject.model_validate(documents["artifacts/multihop-rerank-example/project.json"])
    records = documents["artifacts/full-paper-thinking-false/results.json"]
    claims = [PaperClaim.model_validate(item["claim"])
              for block in records["blocks"].values() for item in block["claims"]]
    claim_ids = [claim.id for claim in claims]
    if (len(claim_ids) != reference["parameters"]["claim_count"]
            or len(set(claim_ids)) != len(claim_ids)
            or claim_ids != reference["claim_ids_in_order"]):
        raise ValueError("Claim sayısı veya kayıt sırası referansla uyuşmuyor.")
    by_id, units = {claim.id: claim for claim in claims}, {unit.id: unit for unit in project.units}
    for case in cases:
        if not isinstance(case["query"], str) or not case["query"].strip():
            raise ValueError(f"Boş sorgu: {case['id']}")
        if case.get("query_from_project") and units[case["id"]].text != case["query"]:
            raise ValueError(f"Proje sorgusu referansla uyuşmuyor: {case['id']}")
        gold = [item["claim_id"] for item in case["relevant"]]
        if not gold or len(set(gold)) != len(gold):
            raise ValueError(f"Gold etiketleri boş veya yinelenmiş: {case['id']}")
        for item in case["relevant"]:
            if item["claim_id"] not in by_id or by_id[item["claim_id"]].text != item["claim_text"]:
                raise ValueError(f"Gold claim referansla uyuşmuyor: {item['claim_id']}")
    return reference, claims, {"reference_path": str(path.resolve()),
                               "reference_sha256": hashlib.sha256(raw).hexdigest(),
                               "input_sha256": input_hashes}


def evaluate_provider(
    provider, reference, claims, batch_size, max_length, model_name=None,
    *, rerank_top_k=0, reranker_model=None,
):
    if type(rerank_top_k) is not int or rerank_top_k < 0:
        raise ValueError("rerank_top_k negatif olmayan bir tam sayı olmalıdır.")
    config, cold_start_ms = None, None
    if provider == "local":
        from rcc.local_embeddings import (
            LocalEmbeddingConfig, _get_cached_embedder, get_local_embedder,
        )

        # CLI modeli yalnızca yerel sağlayıcıyı etkiler.
        config = LocalEmbeddingConfig(
            model_name=LocalEmbeddingConfig().model_name if model_name is None else model_name,
            batch_size=batch_size, max_length=max_length,
        )
        # Süreç içi önbelleği temizle; disk önbelleğini silmeden ilk yüklemeyi ayrı ölç.
        _get_cached_embedder.cache_clear()
        started = time.perf_counter()
        embedder = get_local_embedder(config)
        cold_start_ms = (time.perf_counter() - started) * 1000
        # Corpus pasaj, sorgular query önekiyle aynı modelden geçer.
        passage_embed_fn, query_embed_fn = embedder.embed_passages, embedder.embed_queries
    else:
        # Evren yalnızca açıkça seçildiğinde çağrılır; otomatik fallback/retry yoktur.
        passage_embed_fn = query_embed_fn = resolve_embed_fn(provider)

    reranker = reranker_config = reranker_cold_start_ms = None
    if rerank_top_k:
        from rcc.local_reranker import _get_cached_reranker, get_local_reranker, rerank_candidates

        reranker_config = LocalRerankerConfig(
            model_name=LocalRerankerConfig().model_name if reranker_model is None else reranker_model,
        )
        # Cross-encoder ilk yüklemesi embedding ve warm sürelerinden ayrı tutulur.
        _get_cached_reranker.cache_clear()
        started = time.perf_counter()
        reranker = get_local_reranker(reranker_config)
        reranker_cold_start_ms = (time.perf_counter() - started) * 1000
    claim_ids = [claim.id for claim in claims]
    claim_texts_by_id = {claim.id: claim.text for claim in claims}
    # Pipeline gibi claim'leri bir kez, her sorguyu ayrı embed et; aynı ranker'ı kullan.
    warm_started = time.perf_counter()
    corpus_started = time.perf_counter()
    claim_embeddings = passage_embed_fn([claim.text for claim in claims])
    corpus_embedding_ms = (time.perf_counter() - corpus_started) * 1000
    results = []
    for case in reference["cases"]:
        started = time.perf_counter()
        query_embedding = query_embed_fn([case["query"]])
        rerank_latency_ms, rerank_scores, dense_full = 0.0, {}, None
        if reranker is not None:
            # Aday seçimi, puanlama ve kuyruk koruması ortak modüle aittir.
            dense_full = rank_claims(query_embedding, claim_embeddings, claim_ids, top_k=len(claim_ids))
            rerank_started = time.perf_counter()
            full = rerank_candidates(
                case["query"], dense_full, claim_texts_by_id, top_k=rerank_top_k,
                score_fn=reranker.score_pairs, scores_out=rerank_scores,
            )
            rerank_latency_ms = (time.perf_counter() - rerank_started) * 1000
            rankings = {str(k): full[:k] for k in KS}
            latency_ms = (time.perf_counter() - started) * 1000
            diagnostic_ms = 0.0
        else:
            # Kapalı durumda önceki skorlama ve süre ölçümü aynen devam eder.
            rankings = {str(k): rank_claims(query_embedding, claim_embeddings, claim_ids, top_k=k)
                        for k in KS}
            latency_ms = (time.perf_counter() - started) * 1000
            # Tam sıralama yalnızca tanı içindir; vaka ve warm sürelerine eklenmez.
            diagnostic_started = time.perf_counter()
            full = rank_claims(query_embedding, claim_embeddings, claim_ids, top_k=len(claim_ids))
            diagnostic_ms = (time.perf_counter() - diagnostic_started) * 1000
        positions = {claim_id: index for index, (claim_id, _) in enumerate(full, start=1)}
        gold = [item["claim_id"] for item in case["relevant"]]
        recall, missed = {}, {}
        for k in KS:
            selected = {claim_id for claim_id, _ in rankings[str(k)]}
            recall[str(k)] = len(selected.intersection(gold)) / len(gold)
            missed[str(k)] = {claim_id: positions[claim_id] for claim_id in gold if claim_id not in selected}
        results.append({"case_id": case["id"], "kind": case["kind"], "query": case["query"],
                        "gold_claim_ids": gold, "recall": recall, "latency_ms": latency_ms,
                        "missed_gold_ranks": missed, "rankings": rankings, "full_ranking": full,
                        "diagnostic_ms": diagnostic_ms,
                        "rerank_latency_ms": rerank_latency_ms, "rerank_scores": rerank_scores,
                        "dense_full_ranking": dense_full,
                        "source_only_exclusions": case.get("source_only_exclusions", [])})
    warm_wall_ms = (time.perf_counter() - warm_started) * 1000
    # Payda yalnızca gerçek embedding/sıralama işidir; JSON ve tanısal hesaplar hariç.
    warm_total_ms = corpus_embedding_ms + sum(item["latency_ms"] for item in results)
    text_count = len(claims) + len(results)
    return {
        # Özel model adı ve boş önekler de raporda kullanılan değerleri yansıtsın.
        "provider": provider, "model_name": config.model_name if config is not None else resolve_embedding_model(provider),
        "query_prefix": config.query_prefix if config is not None else "",
        "passage_prefix": config.passage_prefix if config is not None else "",
        "local_config": asdict(config) if config is not None else None,
        "rerank_top_k": rerank_top_k,
        "reranker_model": reranker_config.model_name if reranker_config is not None else None,
        "reranker_config": asdict(reranker_config) if reranker_config is not None else None,
        "reranker_cold_start_ms": reranker_cold_start_ms,
        "reranker_warm_total_ms": sum(item["rerank_latency_ms"] for item in results),
        "cold_start_ms": cold_start_ms, "corpus_embedding_ms": corpus_embedding_ms,
        "warm_wall_ms": warm_wall_ms, "warm_total_ms": warm_total_ms,
        "median_case_ms": statistics.median(item["latency_ms"] for item in results),
        "texts_per_second": text_count * 1000 / warm_total_ms,
        "embedded_text_count": text_count, "embedding_calls": 1 + len(results),
        "macro_recall": {str(k): statistics.mean(item["recall"][str(k)] for item in results) for k in KS},
        "cases": results,
    }


def print_table(headers, rows):
    widths = [max(len(str(row[i])) for row in [headers, *rows]) for i in range(len(headers))]
    print(" | ".join(str(value).ljust(width) for value, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(str(value).ljust(width) for value, width in zip(row, widths)))


def print_report(report):
    runs = report["providers"]
    print("\nDense retrieval: 8 vaka, 123 claim; Recall değerleri 0-1 aralığında.")
    print("cold_start_ms: ilk model yükleme; warm_total_ms: corpus + 8 sorgu/sıralama.")
    # Reranking açıkken tam dense sıralama gerçek işin parçasıdır.
    if any(run["rerank_top_k"] for run in runs.values()):
        print("Vaka latency_ms dense sıralama ve reranking'i içerir; corpus embedding'i hariçtir.")
    else:
        print("Vaka latency_ms corpus yükünü ve tanısal tam sıralamayı içermez.")
    # Boş önekleri ve sondaki boşluğu görünür kılmak için repr kullan.
    for run in runs.values():
        print(f"{run['provider']}: model_name={run['model_name']}, "
              f"query_prefix={run['query_prefix']!r}, passage_prefix={run['passage_prefix']!r}")
        if run["rerank_top_k"]:
            print(f"rerank_top_k={run['rerank_top_k']}, reranker_model={run['reranker_model']}, "
                  f"reranker_cold_start_ms={run['reranker_cold_start_ms']:.2f}, "
                  f"reranker_warm_total_ms={run['reranker_warm_total_ms']:.2f}")
    print_table(
        ["provider", "R@3", "R@5", "R@10", "cold_start_ms", "warm_total_ms", "median_case_ms", "texts/s"],
        [[run["provider"], *[f"{run['macro_recall'][str(k)]:.4f}" for k in KS],
          "n/a" if run["cold_start_ms"] is None else f"{run['cold_start_ms']:.2f}",
          f"{run['warm_total_ms']:.2f}", f"{run['median_case_ms']:.2f}", f"{run['texts_per_second']:.2f}"]
         for run in runs.values()],
    )
    # İki sağlayıcı varsa farkın yönü her zaman Local eksi Evren'dir.
    if len(runs) == 2:
        local, evren = runs["local"], runs["evren"]
        print("\nMakro delta (local - evren): " + ", ".join(
            f"R@{k}={local['macro_recall'][str(k)] - evren['macro_recall'][str(k)]:+.4f}" for k in KS))
    headers = ["vaka"]
    for name in runs:
        headers.extend([f"{name} R@3/5/10", f"{name} ms"])
    if len(runs) == 2:
        headers.extend(["delta R@3/5/10", "delta ms"])
    rows = []
    for index in range(8):
        row = [next(iter(runs.values()))["cases"][index]["case_id"]]
        for run in runs.values():
            case = run["cases"][index]
            row.extend(["/".join(f"{case['recall'][str(k)]:.3f}" for k in KS), f"{case['latency_ms']:.2f}"])
        if len(runs) == 2:
            local, evren = runs["local"]["cases"][index], runs["evren"]["cases"][index]
            row.extend(["/".join(f"{local['recall'][str(k)] - evren['recall'][str(k)]:+.3f}" for k in KS),
                        f"{local['latency_ms'] - evren['latency_ms']:+.2f}"])
        rows.append(row)
    print()
    print_table(headers, rows)
    print("\nKaçırılan gold claim sıraları (1 tabanlı):")
    for name, run in runs.items():
        for case in run["cases"]:
            details = [f"@{k}: " + (", ".join(f"{cid}={rank}" for cid, rank in case["missed_gold_ranks"][str(k)].items()) or "yok") for k in KS]
            print(f"{name} {case['case_id']} | " + " | ".join(details))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--providers", type=providers_arg, default="local")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--max-length", type=positive_int, default=128)
    parser.add_argument("--model-name", default=LocalEmbeddingConfig().model_name)
    # Reranking varsayılan kapalıdır; ilk K aday için açıkça etkinleştirilir.
    parser.add_argument("--rerank-top-k", type=nonnegative_int, default=0)
    parser.add_argument("--reranker-model", default=LocalRerankerConfig().model_name)
    args = parser.parse_args(argv)
    try:
        reference, claims, metadata = load_reference(args.reference)
        report = {
            "schema_version": "1.0", **metadata,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(), "torch_version": torch.__version__,
            "transformers_version": version("transformers"), "platform": platform.platform(),
            "torch_num_threads": torch.get_num_threads(),
            "requested_providers": args.providers, "batch_size": args.batch_size,
            "max_length": args.max_length, "claim_count": len(claims), "case_count": 8,
            "requested_local_model_name": args.model_name,
            "rerank_top_k": args.rerank_top_k,
            "reranker_model": args.reranker_model if args.rerank_top_k else None,
            "ks": list(KS), "label_policy": reference["label_policy"],
            "reference_frozen_at": reference["frozen_at"],
            "timing_policy": {"clock": "time.perf_counter", "unit": "ms",
                              "cold_start": "process cache cleared; disk cache retained; downloads included if needed",
                              "warm_total": "corpus embedding + sum(query embedding + rank_claims at K=3,5,10)",
                              "case_latency": "query embedding + rank_claims at K=3,5,10; corpus excluded",
                              "texts_per_second": "(claim_count + case_count) / warm_total_seconds",
                              "diagnostics": "full ranking excluded from warm_total and case_latency"},
            "providers": {},
        }
        if args.rerank_top_k:
            # Dense cosine skorları korunur; yeni logitler ayrı alanda raporlanır.
            report["timing_policy"]["warm_total"] = "corpus embedding + sum(query embedding + dense full ranking + reranking)"
            report["timing_policy"]["case_latency"] = "query embedding + dense full ranking + reranking; corpus excluded"
            report["timing_policy"]["diagnostics"] = "full ranking is part of reranking and included in case_latency"
            report["ranking_score_policy"] = "original dense cosine scores retained; rerank_scores contains cross-encoder logits"
        for provider in args.providers:
            print(f"Sağlayıcı hazırlanıyor: {provider}", flush=True)
            report["providers"][provider] = evaluate_provider(
                provider, reference, claims, args.batch_size, args.max_length, args.model_name,
                rerank_top_k=args.rerank_top_k, reranker_model=args.reranker_model,
            )
        print_report(report)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
                                   + "\n", encoding="utf-8")
            print(f"\nJSON raporu: {args.output.resolve()}")
    except Exception as exc:
        print(f"Benchmark tamamlanamadı: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

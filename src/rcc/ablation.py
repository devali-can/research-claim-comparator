"""Dondurulmuş ablation verisi, Recall ölçümü ve doğrulanabilir rapor çıktıları."""

import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter


KS = (3, 5, 10, 25, 50)
CORPUS_KEY = "artifacts/full-paper-thinking-false/results.json"
TABLE_START = "<!-- ABLATION_TABLE_START -->"
TABLE_END = "<!-- ABLATION_TABLE_END -->"
METHODS = (
    "bm25", "dense_e5_small", "dense_e5_base", "dense_evren",
    "hybrid_rrf_e5_small", "hybrid_rrf_evren", "dense_e5_small_rerank25",
    "dense_evren_rerank25", "hybrid_rrf_e5_small_rerank25", "hybrid_rrf_evren_rerank25",
)


def file_sha256(path):
    """Dosyanın ham baytlarını SHA-256 ile özetler."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical_json(value):
    """Kayıt hash'i için alan sırasından bağımsız, sonlu JSON üretir."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_frozen_inputs(reference_path, corpus_path, evren_path):
    """Referans, korpus ve kayıtlı EVREN koşusunun aynı veri sürümüne ait olduğunu doğrular."""
    reference, corpus = read_json(reference_path), read_json(corpus_path)
    dataset_hash, corpus_hash = file_sha256(reference_path), file_sha256(corpus_path)
    saved = read_json(evren_path)
    _validate_saved_hashes(saved, dataset_hash, corpus_hash)
    reference_inputs = {k.replace("\\", "/"): v for k, v in reference["inputs"].items()}
    if reference_inputs.get(CORPUS_KEY) != corpus_hash:
        raise ValueError("Referansın corpus_sha256 değeri güncel korpusla uyuşmuyor.")
    claims = [item["claim"] for block in corpus["blocks"].values() for item in block["claims"]]
    ids = [claim["id"] for claim in claims]
    if (not ids or len(set(ids)) != len(ids) or ids != reference["claim_ids_in_order"]
            or len(ids) != reference["parameters"]["claim_count"]):
        raise ValueError("Claim sayısı veya sırası dondurulmuş referansla uyuşmuyor.")
    texts = {claim["id"]: claim["text"] for claim in claims}
    case_ids = [case["id"] for case in reference["cases"]]
    if not case_ids or len(set(case_ids)) != len(case_ids):
        raise ValueError("Vaka kimlikleri boş veya yinelenmiş.")
    for case in reference["cases"]:
        gold = [item["claim_id"] for item in case["relevant"]]
        if not gold or len(set(gold)) != len(gold) or not case["query"].strip():
            raise ValueError("Sorgu ve benzersiz gold kayıtları gerekli.")
        for item in case["relevant"]:
            if texts.get(item["claim_id"]) != item["claim_text"]:
                raise ValueError("Gold claim metni güncel korpusla uyuşmuyor.")
    return reference, claims, {"dataset_sha256": dataset_hash, "corpus_sha256": corpus_hash}


def _validate_saved_hashes(saved, dataset_hash, corpus_hash):
    # Kayıtlı metrikler yerine yalnızca aynı girdilerin aday sıraları kullanılır.
    if saved.get("reference_sha256") != dataset_hash:
        raise ValueError("dataset_sha256 kayıtlı referans hash'i ile uyuşmuyor.")
    inputs = {k.replace("\\", "/"): v for k, v in saved.get("input_sha256", {}).items()}
    if inputs.get(CORPUS_KEY) != corpus_hash:
        raise ValueError("corpus_sha256 kayıtlı korpus hash'i ile uyuşmuyor.")


def load_replay(path, provider, reference, claim_ids, hashes, *, optional=False):
    """Her vaka için tam, benzersiz ve sonlu skorlu sıralama okur; isteğe bağlı eksik kaydı atlar."""
    path = Path(path)
    if optional and not path.exists():
        return None
    saved = read_json(path)
    _validate_saved_hashes(saved, hashes["dataset_sha256"], hashes["corpus_sha256"])
    run = saved.get("providers", {}).get(provider, {})
    cases = run.get("cases", [])
    if optional and (not cases or any(not case.get("full_ranking") for case in cases)):
        return None
    by_id = {case["case_id"]: case for case in cases}
    if len(by_id) != len(cases) or set(by_id) != {case["id"] for case in reference["cases"]}:
        raise ValueError("Replay vakaları referansla uyuşmuyor.")
    rankings = {}
    for case in reference["cases"]:
        item = by_id[case["id"]]
        gold = [value["claim_id"] for value in case["relevant"]]
        if item.get("query") != case["query"] or item.get("gold_claim_ids") != gold:
            raise ValueError("Replay sorgusu veya gold kimlikleri değişmiş.")
        ranking = item.get("full_ranking", [])
        if len(ranking) != len(claim_ids) or {pair[0] for pair in ranking} != set(claim_ids):
            raise ValueError("Replay full_ranking bütün claim'leri tam bir kez içermeli.")
        if any(type(score) not in (int, float) or not math.isfinite(score) for _, score in ranking):
            raise ValueError("Replay skorları sonlu sayı olmalı.")
        rankings[case["id"]] = [(cid, float(score)) for cid, score in ranking]
    return rankings, {
        "model_name": run["model_name"], "saved_config": run.get("local_config"),
        "replay_file": path.as_posix(), "replay_sha256": file_sha256(path),
        "original_run_date_utc": saved.get("created_at_utc"),
    }


def recall_metrics(cases, rankings, ks=KS):
    """Çoklu-gold Recall'u vaka başına ve makro ortalama olarak hesaplar; Hit@K kullanmaz."""
    if not cases:
        raise ValueError("En az bir değerlendirme vakası gerekli.")
    per_case, missed = {}, {}
    for case in cases:
        gold = {item["claim_id"] for item in case["relevant"]}
        if not gold:
            raise ValueError("Gold kümesi boş olamaz.")
        ids = [pair[0] for pair in rankings[case["id"]]]
        if len(ids) != len(set(ids)):
            raise ValueError("Sıralama yinelenen claim içeremez.")
        positions = {cid: index for index, cid in enumerate(ids, 1)}
        per_case[case["id"]], missed[case["id"]] = {}, {}
        for k in ks:
            selected = set(ids[:k])
            per_case[case["id"]][str(k)] = len(selected & gold) / len(gold)
            # BM25'te hiç eşleşmeyen gold için sıra null kalır; sıfır skorlu kuyruk eklenmez.
            missed[case["id"]][str(k)] = {cid: positions.get(cid) for cid in sorted(gold - selected)}
    return {
        "recall": {str(k): statistics.mean(values[str(k)] for values in per_case.values()) for k in ks},
        "per_case_recall": per_case, "missed_gold_ranks": missed,
    }


def measure_method(method, stage1, reference, texts, metadata, *, score_fn=None, clock=perf_counter):
    """Bir ısınma çağrısını dışarıda tutup her sorgunun yerel çalışma süresini ölçer."""
    cases = reference["cases"]
    rerank_top_k = metadata["rerank_top_k"]
    if rerank_top_k:
        from rcc.local_reranker import rerank_candidates

    def evaluate(case):
        started = clock()
        ranking = stage1(case)
        rerank_ms, scores = None, {}
        if rerank_top_k:
            rerank_started = clock()
            reranked = rerank_candidates(
                case["query"], ranking, texts, top_k=rerank_top_k,
                score_fn=score_fn, scores_out=scores,
            )
            rerank_ms = (clock() - rerank_started) * 1000
            if (reranked[rerank_top_k:] != ranking[rerank_top_k:]
                    or set(reranked[:rerank_top_k]) != set(ranking[:rerank_top_k])):
                raise ValueError("Reranking ilk K aday kümesini veya kuyruğu değiştirdi.")
            ranking = reranked
        return ranking, (clock() - started) * 1000, rerank_ms, scores

    evaluate(cases[0])  # Isınmanın skorları ve süreleri kayda dahil edilmez.
    rankings, latencies, rerank_times, rerank_scores = {}, {}, [], {}
    for case in cases:
        ranking, elapsed, rerank_ms, scores = evaluate(case)
        rankings[case["id"]], latencies[case["id"]] = ranking, elapsed
        if rerank_ms is not None:
            rerank_times.append(rerank_ms)
            rerank_scores[case["id"]] = scores
    return {
        **metadata, "run_date_utc": datetime.now(timezone.utc).isoformat(), "method": method,
        "case_count": len(cases), "claim_count": len(texts), "ks": list(KS),
        **recall_metrics(cases, rankings), "median_case_ms": statistics.median(latencies.values()),
        "warm_total_ms": sum(latencies.values()),
        "rerank_median_ms": statistics.median(rerank_times) if rerank_times else None,
        "per_case_ms": latencies, "full_rankings": rankings, "rerank_scores": rerank_scores,
        "warmup_calls": 1, "evren_api_calls": 0,
        "timing_policy": "Query time: stage1 + optional rerank; preparation and warm-up excluded. Replay excludes original embedding/API time.",
    }


def seal_record(record):
    """Her deney satırını kendi içeriğinin hash'iyle mühürler."""
    record = {k: v for k, v in record.items() if k != "record_sha256"}
    return {**record, "record_sha256": hashlib.sha256(canonical_json(record).encode("utf-8")).hexdigest()}


def atomic_write(path, content):
    """Tamamlanmamış çıktının önceki dosyanın yerini almasını engeller."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_runs(path):
    """JSONL içindeki her satırın bütünlük hash'ini doğrular."""
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("record_sha256") != seal_record(row)["record_sha256"]:
            raise ValueError(f"JSONL satır {number}: record_sha256 uyuşmuyor.")
        rows.append(row)
    return rows


def write_runs(path, rows, *, overwrite=True):
    """Varsayılan olarak temiz bir JSONL üretir; append önceki satırları da doğrular."""
    previous = read_runs(path) if not overwrite and Path(path).exists() else []
    atomic_write(path, "".join(canonical_json(seal_record(row)) + "\n" for row in [*previous, *rows]))


def latest_runs(rows):
    """Tek veri sürümünde her yöntemin son koşusunu sabit sırayla seçer."""
    if not rows or len({(r["dataset_sha256"], r["corpus_sha256"]) for r in rows}) != 1:
        raise ValueError("Tablo için aynı veri/korpus sürümüne ait koşular gerekli.")
    latest = {row["method"]: row for row in rows}
    order = [name for name in METHODS if name in latest] + sorted(set(latest) - set(METHODS))
    return [latest[name] for name in order]


def render_table(rows):
    """Tablodaki bütün sayıları yalnızca JSONL kayıtlarından üretir."""
    lines = [
        "| Yöntem | 1. Aşama | Rerank | R@3 | R@5 | R@10 | R@25 | R@50 | Medyan Süre (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in latest_runs(rows):
        note = ""
        if row["stage1_source"] == "saved_replay":
            note = " (replay + rerank)" if row["rerank_top_k"] else " (replay)"
        values = " | ".join(f"{row['recall'][str(k)]:.4f}" for k in KS)
        rerank = f"@{row['rerank_top_k']}" if row["rerank_top_k"] else "kapalı"
        lines.append(f"| {row['method']} | {row['stage1_source']} | {rerank} | {values} | {row['median_case_ms']:.3f}{note} |")
    return "\n".join(lines)


def render_block(rows):
    """Hash, tablo ve sayısal bulguları aynı kayıt kümesinden oluşturur."""
    rows = latest_runs(rows)
    first = rows[0]
    best = max(row["recall"]["5"] for row in rows)
    winners = ", ".join(f"`{r['method']}`" for r in rows if r["recall"]["5"] == best)
    by_method = {row["method"]: row for row in rows}
    lines = [
        f"Veri seti SHA-256: `{first['dataset_sha256']}`",
        f"Korpus SHA-256: `{first['corpus_sha256']}`", "", render_table(rows), "",
        "### Bulgular ve ölçüm sınırları", "",
        f"- Ana ölçüt R@5'e göre en yüksek sonuç: {winners}; R@5 = **{best:.4f}**.",
    ]
    a, b = by_method.get("dense_evren_rerank25"), by_method.get("hybrid_rrf_e5_small_rerank25")
    if a and b:
        lines.append(f"- EVREN + rerank@25: R@3/5/10 = {a['recall']['3']:.4f}/{a['recall']['5']:.4f}/{a['recall']['10']:.4f}; "
                     f"RRF + E5-small + rerank@25: {b['recall']['3']:.4f}/{b['recall']['5']:.4f}/{b['recall']['10']:.4f}.")
    for row in rows:
        base = by_method.get(row["method"].removesuffix("_rerank25"))
        if row["rerank_top_k"] and base:
            lines.append(f"- `{row['method']}` için ilk aşamanın R@25 tavanı {base['recall']['25']:.4f}, R@50 değeri {base['recall']['50']:.4f}. "
                         "Yalnızca ilk 25'in sıralanması R@25/R@50'yi değiştirmez; ilk 25 dışında kalan gold, reranking ile ilk beşe giremez.")
    lines.extend([
        f"- Referans **tek makale, {first['case_count']} vaka, {first['claim_count']} claim** içerir. Bir vakanın Recall'u 0'dan 1'e değişirse makro skor "
        f"**{100 / first['case_count']:.1f} yüzde puan** oynar. Çoklu-gold vakalarda tek gold kazanımının katkısı daha küçüktür. Genelleme için bağımsız makaleler gerekir.",
        "- H01/C01 önceden görülmüş geliştirme vakalarıdır; gold etiketler bütün alakalı claim'leri kapsamaz. Çıkarılmamış kaynak kanıtı Recall paydasına eklenmez.",
        "- Süreler bir ısınma çağrısından sonra sorgu başına ölçülür; model yükleme, korpus embedding'i ve BM25 indeks hazırlığı hariçtir. Hazırlık süreleri JSONL'dedir.",
        "- Replay süreleri önceki EVREN/API veya E5-base çıkarım maliyetini içermez; canlı CPU süreleriyle uçtan uca hız kıyası değildir. EVREN hibritlerinde BM25/RRF yerelde hesaplanır.",
        "- BM25 yalnızca pozitif skorları döndürür; sıfır skorlu adaylarla kuyruk doldurulmaz. Listede olmayan gold sırası JSONL'de null'dır.",
        f"- RRF k0=60; aday havuzu: {next((r['rrf_candidate_k'] for r in rows if r['rrf_candidate_k']), 'uygulanmadı')}. Bu havuz, eski candidate_k=20 deneyinden farklıdır.",
        "- Yerel E5 ve cross-encoder max_length=512 kullanır. EVREN'in kayıtlı sıralaması korunur; sunucu tarafındaki token sınırı yeniden ayarlanmaz.",
        "- Tablo ve bu bulgular `artifacts/ablation_runs.jsonl` üzerinden otomatik üretilir. Her satır veri/korpus hash'lerine ek olarak record_sha256 içerir.",
    ])
    for skipped in first.get("skipped_methods", []):
        lines.append(f"- Atlanan yöntem: {skipped}.")
    return "\n\n".join(lines[:2]) + "\n\n" + "\n".join(lines[2:])


README_TEMPLATE = """# Research Claim Comparator

Araştırma projesinin hipotez ve katkı iddialarını, bir makaleden çıkarılmış ve
kaynak alıntıları doğrulanmış claim'lerle karşılaştırır. Sonuçları JSON ve
Markdown raporları olarak üretir.

## Mimari

Proje Markdown/PDF → doğrulanmış claim korpusu → dense aday getirme → isteğe bağlı
yerel cross-encoder reranking → comparator → kanıt bağlantılı rapor.
Yerel E5, attention-mask ile mean pooling ve L2 normalizasyonu kullanır.
Pipeline, rerank@25 için 25 aday getirebilir; comparator'a en fazla 5 aday verir.
Bu ablation ayrıca BM25 ve RRF seçeneklerini üretim davranışını değiştirmeden ölçer.

## Kurulum ve kullanım

Python 3.11+ ve model/bağımlılıkların önceden kurulmuş olması gerekir.

```powershell
python -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -e . pytest
```

### Çevrimdışı yerel ablation

E5-small ve mMiniLM cross-encoder önbellekte bulunmalıdır. Koşucu model yüklerken
local_files_only=True kullanır ve ağ bağlantılarını engeller. EVREN ile E5-base
yalnızca mevcut JSON sıralamalarından okunur; yeni EVREN isteği veya model indirmesi yoktur.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.\\.venv\\Scripts\\python.exe scripts/run_ablation.py --overwrite --update-readme
```

### Ana karşılaştırma CLI'sı

Bayraklar mevcut scripts/run_rcc.py arayüzüne aittir. Yardım çevrimdışı açılabilir:

```powershell
.\\.venv\\Scripts\\python.exe scripts/run_rcc.py --help
```

Aşağıdaki ayrı iş akışı EVREN kimlik bilgisi ve API erişimi gerektirir; tam
çevrimdışı değildir. HF_HUB_OFFLINE yalnızca Hugging Face model erişimini sınırlar.
Ablation bu komutu çalıştırmaz.

```powershell
.\\.venv\\Scripts\\python.exe scripts/run_rcc.py `
  --project examples/multihop-rerank-project.md `
  --paper sample_paper.pdf `
  --config examples/demo-config.json `
  --output-dir reports/rcc-demo `
  --rerank-top-k 25
```

## Ablation sonuçları

<!-- ABLATION_TABLE_START -->
<!-- ABLATION_TABLE_END -->

## Yeniden üretme ve testler

JSONL varsayılan olarak temiz üretilir; --append eski hash'li satırları korur.
CPU thread ve yerel model batch boyutları 4'tür; süreler donanıma bağlıdır. Aynı günlükten tabloyu
yeniden üretmek model veya ağ erişimi gerektirmez:

```powershell
.\\.venv\\Scripts\\python.exe scripts/render_ablation_table.py
.\\.venv\\Scripts\\python.exe -m pytest tests/test_local_embeddings.py tests/test_ablation.py
.\\.venv\\Scripts\\python.exe -m pytest
```
"""


def update_readme(path, rows):
    """Yalnızca tek marker çiftinin içini değiştirir; yinelenen çalıştırma aynı metni üretir."""
    path = Path(path)
    content = path.read_text(encoding="utf-8") if path.exists() else README_TEMPLATE
    if content.count(TABLE_START) != 1 or content.count(TABLE_END) != 1:
        raise ValueError("README tam bir başlangıç/bitiş marker çifti içermeli.")
    start, end = content.index(TABLE_START) + len(TABLE_START), content.index(TABLE_END)
    if start > end:
        raise ValueError("README marker sırası geçersiz.")
    atomic_write(path, content[:start] + "\n\n" + render_block(rows) + "\n\n" + content[end:])

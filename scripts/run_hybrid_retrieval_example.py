"""Run the offline smoke test and compare saved claims without a comparator."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError

from rcc.bm25 import build_bm25_index, rank_bm25
from rcc.contracts.claims import PaperClaim
from rcc.contracts.project import ResearchProject
from rcc.evren_adapter import embed_texts
from rcc.hybrid import rank_hybrid
from rcc.retrieval import rank_claims


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "artifacts/multihop-rerank-example/project.json"
CLAIMS = ROOT / "artifacts/full-paper-thinking-false/results.json"
REPORT = ROOT / "reports/hybrid-retrieval-evaluation.md"
TARGETS = {"H01": ("PC92", "PC93"), "C01": ("PC78",)}
TOP_K = 5
CANDIDATE_K = 20


def cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", "")


def failure_reason(exc: Exception) -> str:
    if isinstance(exc, HTTPError):
        return f"HTTP {exc.code}: embedding servisi isteği tamamlanamadı."
    if isinstance(exc, URLError):
        return f"URLError ({type(exc.reason).__name__}): embedding bağlantısı kurulamadı."
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return f"{type(exc).__name__}: embedding bağlantısı tamamlanamadı."
    if isinstance(exc, ValueError):
        return f"ValueError: {exc}"
    return f"{type(exc).__name__}: koşu tamamlanamadı; ham hata içeriği kaydedilmedi."


def main() -> int:
    lines = [
        "# Hybrid retrieval değerlendirmesi",
        "",
        "Tarih: 5 Aralık 2026 (Europe/Istanbul).",
        "",
        "## API’siz duman testi",
        "",
        "Komut (repo kökünden):",
        "",
        "```powershell",
        r".\.venv\Scripts\python.exe -B -m pytest -q tests/test_hybrid.py -p no:cacheprovider",
        "```",
        "",
    ]
    test = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "tests/test_hybrid.py",
         "-p", "no:cacheprovider"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    lines.extend(["```text", test.stdout.strip(), test.stderr.strip(), "```", ""])
    lines.append(f"Test çıkış kodu: {test.returncode}. Testte embedding/API çağrısı: 0.")
    lines.extend([
        "",
        "Üç sentetik claim ve sabit iki boyutlu tensor kullanıldı. Dense ilk 2: "
        "PC01, PC02; BM25 ilk 2: PC02, PC03. candidate_k=2 ve top_k=1 ile "
        "ortak PC02 birinci seçilir.",
        "",
        "Mevcut RRF enumerate ile sıfırdan sayar: PC02 katkısı "
        "1/61 + 1/60 = 0.033060109290. Bu test mevcut davranışı doğrular; "
        "1’den başlayan sıra tanımına geçilmedi, sıralama ve RRF kodu değiştirilmedi.",
        "",
        "## Gerçek veri koşusu",
        "",
        "Komut (aynı betik duman testini de çalıştırır):",
        "",
        "```powershell",
        r".\.venv\Scripts\python.exe -B -X utf8 scripts/run_hybrid_retrieval_example.py",
        "```",
        "",
        "Çıktı top_k=5; hybrid candidate_k=20. BM25 indeksi bir kez kurulur. "
        "Makale embedding’leri bir kez, her sorgunun embedding’i bir kez üretilir; "
        "dense ve hybrid aynı tensor nesnelerini kullanır. Otomatik retry ve comparator çağrısı yoktur.",
        "",
        "Yöntem süreleri tek ölçümdür; embedding ve indeks hazırlama hariçtir. "
        "Tanısal tam sıralama süreleri bu ölçümlere dahil değildir. "
        "BM25 yalnızca pozitif skorlu adayları içerir. Hybrid hedef sıraları, "
        "candidate_k=20 sabit tutularak iki listenin birleşiminde hesaplanır; "
        "123 claim’in tamamının hybrid sırası değildir.",
        "",
    ])
    embedding_calls = []
    runs = {}
    completed = False

    def save() -> None:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def embed(label, texts):
        record = {"label": label, "count": len(texts), "success": False}
        embedding_calls.append(record)
        print(f"Embedding: {label}, metin sayısı={len(texts)}; retry yok.", flush=True)
        started = perf_counter()
        try:
            tensor = embed_texts(texts)
            record["success"] = True
            record["shape"] = list(tensor.shape)
            return tensor
        finally:
            record["seconds"] = perf_counter() - started

    try:
        if test.returncode:
            raise RuntimeError("Duman testi başarısız; gerçek embedding koşusu atlandı")
        project = ResearchProject.model_validate_json(PROJECT.read_text(encoding="utf-8"))
        records = json.loads(CLAIMS.read_text(encoding="utf-8"))
        claims = [
            PaperClaim.model_validate(item["claim"])
            for block in records["blocks"].values()
            for item in block["claims"]
        ]
        claim_ids = [claim.id for claim in claims]
        claim_texts = [claim.text for claim in claims]
        by_id = {claim.id: claim for claim in claims}
        units = {unit.id: unit for unit in project.units}
        if len(claim_ids) != 123 or len(set(claim_ids)) != 123:
            raise ValueError("Beklenen 123 benzersiz claim bulunamadı")
        if not all(unit_id in units for unit_id in TARGETS):
            raise ValueError("H01 veya C01 bulunamadı")
        if not all(target in by_id for targets in TARGETS.values() for target in targets):
            raise ValueError("Beklenen hedef claim bulunamadı")
        for path in (PROJECT, CLAIMS):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"- `{path.relative_to(ROOT).as_posix()}` — SHA-256: `{digest}`")
        lines.extend(["", f"Claim sayısı: {len(claim_ids)}; kayıt sırası korunmuştur.", ""])
        started = perf_counter()
        index = build_bm25_index(claim_texts)
        lines.extend([f"BM25 indeks hazırlama: {perf_counter() - started:.6f} sn.", ""])

        for unit_id in TARGETS:
            started = perf_counter()
            top = rank_bm25(units[unit_id].text, index, claim_ids, top_k=TOP_K)
            elapsed = perf_counter() - started
            full = rank_bm25(units[unit_id].text, index, claim_ids, top_k=len(claim_ids))
            runs[unit_id] = {"BM25": {"top": top, "full": full, "seconds": elapsed}}

        claim_embeddings = embed("123 claim", claim_texts)
        for unit_id in TARGETS:
            unit = units[unit_id]
            query_embedding = embed(unit_id, [unit.text])
            for name, rank in (
                ("Dense", lambda k: rank_claims(
                    query_embedding, claim_embeddings, claim_ids, top_k=k)),
                ("Hybrid", lambda k: rank_hybrid(
                    unit.text, query_embedding, claim_embeddings, index, claim_ids,
                    candidate_k=CANDIDATE_K, top_k=k)),
            ):
                started = perf_counter()
                top = rank(TOP_K)
                elapsed = perf_counter() - started
                full = rank(len(claim_ids))
                if top != full[:TOP_K]:
                    raise ValueError("Tanısal sıralama ile top-5 uyuşmuyor")
                runs[unit_id][name] = {"top": top, "full": full, "seconds": elapsed}
        completed = True
    except Exception as exc:
        reason = failure_reason(exc)
        print(reason, flush=True)
        print("Rapor yazılmadı; koşunun tamamı başarılı olmalı.", flush=True)
        return 1

    lines.extend([
        "## Embedding çağrıları",
        "",
        f"embed_texts çağrı denemesi: {len(embedding_calls)}; "
        f"başarılı: {sum(record['success'] for record in embedding_calls)}. "
        "Başarısız deneme varsa başarılı API sonucu olarak sayılmadı.",
        "",
        "| Girdi | Metin sayısı | Durum | Tensor şekli | Süre (sn) |",
        "|---|---:|---|---|---:|",
    ])
    for record in embedding_calls:
        lines.append(
            f"| {record['label']} | {record['count']} | "
            f"{'başarılı' if record['success'] else 'başarısız'} | "
            f"{record.get('shape', 'yok')} | {record['seconds']:.6f} |"
        )
    lines.extend(["", "Embedding çağrı süreleri toplamı: "
                  f"{sum(record['seconds'] for record in embedding_calls):.6f} sn.", ""])

    for unit_id, targets in TARGETS.items():
        lines.extend([f"## {unit_id}", ""])
        if unit_id not in runs:
            lines.extend(["Bu sorgu için sıralama üretilemedi.", ""])
            continue
        lines.extend([f"Sorgu: {cell(units[unit_id].text)}", ""])
        for name in ("Dense", "BM25", "Hybrid"):
            result = runs[unit_id].get(name)
            if result is None:
                lines.extend([f"### {name}", "", "Üretilemedi; embedding koşusu tamamlanmadı.", ""])
                continue
            lines.extend([
                f"### {name}", "",
                f"Süre: {result['seconds']:.6f} sn. Tanısal sıralamadaki aday sayısı: {len(result['full'])}.",
                "", "| Sıra | Claim | Skor | Metin |", "|---:|---|---:|---|",
            ])
            for position, (claim_id, score) in enumerate(result["top"], start=1):
                lines.append(f"| {position} | {claim_id} | {score:.9f} | {cell(by_id[claim_id].text)} |")
            lines.append("")
        lines.extend([
            "### Hedef aday sıraları", "",
            "| Hedef | Yöntem | Sıra | Top-5 durumu |", "|---|---|---|---|",
        ])
        for target in targets:
            for name in ("Dense", "BM25", "Hybrid"):
                result = runs[unit_id].get(name)
                if result is None:
                    position, status = "ölçülemedi", "koşu tamamlanmadı"
                else:
                    positions = {claim_id: i for i, (claim_id, _) in enumerate(result["full"], start=1)}
                    position = positions.get(target)
                    if position is None:
                        status = "ilk 5 dışında; " + (
                            "candidate_k=20 birleşim havuzunda yok" if name == "Hybrid"
                            else "pozitif BM25 eşleşmesi yok"
                        )
                        position = "yok"
                    else:
                        status = "ilk 5 içinde" if position <= TOP_K else "ilk 5 dışında"
                lines.append(f"| {target} | {name} | {position} | {status} |")
        lines.append("")
        hybrid = runs[unit_id].get("Hybrid")
        if hybrid:
            hybrid_ids = [claim_id for claim_id, _ in hybrid["top"]]
            for baseline in ("Dense", "BM25"):
                base_ids = [claim_id for claim_id, _ in runs[unit_id][baseline]["top"]]
                gained = [claim_id for claim_id in hybrid_ids if claim_id not in base_ids]
                lost = [claim_id for claim_id in base_ids if claim_id not in hybrid_ids]
                lines.append(f"Hybrid / {baseline} top-5 farkı — kazandırdığı: "
                             f"{', '.join(gained) or 'yok'}; çıkardığı: {', '.join(lost) or 'yok'}.")
                lines.append("")

    lines.extend([
        "## Yorum sınırı", "",
        "Bu iki örnek için aday seçimi karşılaştırmasıdır. Hedef ID’ler bütün alakalı "
        "claim’lerin etiketlenmiş kümesi değildir; Recall@5 veya genel başarı artışı "
        "iddiası çıkarılmadı. Skorlar yöntemler arasında aynı ölçek olarak yorumlanmamalıdır.",
        "",
        f"Gerçek veri koşusu durumu: {'tamamlandı' if completed else 'tamamlanamadı / kısmi sonuç'}.",
    ])
    save()
    print(f"Rapor: {REPORT.relative_to(ROOT)}", flush=True)
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())

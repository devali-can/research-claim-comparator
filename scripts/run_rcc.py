"""Markdown proje ve PDF makaleden JSON ve Markdown karşılaştırma raporu üretir."""

import argparse
import json
import logging
import math
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from rcc import evren_adapter
from rcc.llm_cache import CachedLLMClient
from rcc.llm_client import LLMClient
from rcc.paper_claim_pipeline import run_paper_claim_pipeline
from rcc.pipeline import resolve_reranking_config, run_comparison_pipeline, validate_retrieval_config
from rcc.project_markdown import parse_project_markdown
from rcc.report import render_markdown
from rcc.text_utils import sha256_hex


REPORT_NAMES = ("comparison-report.json", "comparison-report.md")


def _check_credentials(value, api_key):
    if isinstance(value, dict):
        for name, item in value.items():
            field = name.casefold().replace("-", "").replace("_", "").replace(" ", "")
            if field.endswith(("apikey", "apitoken", "accesstoken", "authtoken", "password", "secret")) or field in {
                "authorization", "token", "bearer", "credentials",
            }:
                raise ValueError("Config kimlik bilgisi içeremez. API anahtarını ortamdan sağlayın.")
            _check_credentials(name, api_key)
            _check_credentials(item, api_key)
    elif isinstance(value, list):
        for item in value:
            _check_credentials(item, api_key)
    elif isinstance(value, str) and api_key and api_key in value:
        raise ValueError("Config içinde ortamın API anahtarı bulundu.")


def _read_config(path, api_key, *, rerank_top_k=0):
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("Tam config bir JSON nesnesi olmalı.")
    _check_credentials(record, api_key)
    for name in ("extraction", "comparison"):
        stage = record.get(name)
        if not isinstance(stage, dict) or not isinstance(stage.get("model"), str) or not stage["model"].strip():
            raise ValueError(f"Config içinde {name}.model gerekli.")
        if not isinstance(stage.get("settings"), dict):
            raise ValueError(f"Config içinde {name}.settings bir nesne olmalı.")
        if "timeout" in stage:
            timeout = stage["timeout"]
            if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError(f"{name}.timeout pozitif ve sonlu olmalı.")
    taxonomy = record.get("taxonomy_version")
    if not isinstance(taxonomy, str) or not taxonomy.strip() or taxonomy != taxonomy.strip():
        raise ValueError("Config içinde geçerli taxonomy_version gerekli.")
    if record.get("pipeline_config") not in (None, "C"):
        raise ValueError("Bu akış pipeline_config C kullanır.")
    validate_retrieval_config(record.get("retrieval"))
    if rerank_top_k > 0:
        # Etkin ayarları çıkarımdan önce snapshot ve ortak hash'e ekle.
        record["reranking"] = resolve_reranking_config(rerank_top_k)
    canonical = json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return record, canonical


def _parse_paper(path):
    from rcc.pdf_parser import parse_pdf

    return parse_pdf(path, language="tr")


def _client_for(stage, cache_dir):
    transport = (evren_adapter.EvrenGenerateCall(timeout=stage["timeout"]) if "timeout" in stage
                 else evren_adapter.EvrenGenerateCall())
    hit = False

    def on_miss(messages, *, model, settings):
        nonlocal hit
        hit = False
        return transport(messages, model=model, settings=settings)

    cache = CachedLLMClient(LLMClient(on_miss), cache_dir, provider_id=evren_adapter._CHAT_COMPLETIONS_URL)

    def generate(messages, *, model, settings):
        nonlocal hit
        hit = True
        return cache.generate(messages, model=model, settings=settings)

    return LLMClient(generate), lambda: hit


def _publish_reports(directory, report_json, markdown):
    lock = directory / ".rcc-publish.lock"
    with lock.open("x"):
        pass
    try:
        with TemporaryDirectory(dir=directory) as temp:
            staging = Path(temp)
            for name, content in zip(REPORT_NAMES, (report_json, markdown), strict=True):
                (staging / name).write_text(content, encoding="utf-8", newline="\n")
                if (directory / name).exists():
                    shutil.copy2(directory / name, staging / (name + ".bak"))
            published = []
            try:
                for name in REPORT_NAMES:
                    (staging / name).replace(directory / name)
                    published.append(name)
            except BaseException:
                for name in reversed(published):
                    backup = staging / (name + ".bak")
                    if backup.exists():
                        backup.replace(directory / name)
                    else:
                        (directory / name).unlink()
                raise
    finally:
        lock.unlink()


def _nonnegative_int(value):
    """Kapalı reranking için sıfırı kabul eder; negatif K değerini reddeder."""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("rerank_top_k negatif olmayan bir tam sayı olmalı.")
    return number


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "paper", "config", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    # İsteğe bağlı ikinci sıralama aşaması varsayılan olarak kapalıdır.
    parser.add_argument("--rerank-top-k", type=_nonnegative_int, default=0)
    args = parser.parse_args(argv)
    key = os.environ.get("EVREN_API_KEY", "").strip()
    phase = "config"
    try:
        record, canonical = _read_config(args.config, key, rerank_top_k=args.rerank_top_k)
        phase = "proje Markdown"
        project = parse_project_markdown(args.project.read_text(encoding="utf-8"),
                                         project_id=args.project.stem, language="tr")
        phase = "PDF"
        paper = _parse_paper(args.paper.resolve(strict=True))
        phase = "istemci"
        if not key:
            raise ValueError("EVREN_API_KEY eksik.")

        phase = "config kaydı ve çıktı yolları"
        directory = args.output_dir.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        snapshot = directory / f"config-{sha256_hex(canonical)}.json"
        for name in REPORT_NAMES:
            target = directory / name
            if target.is_symlink() or (target.exists() and (
                not target.is_file() or any(target.samefile(p) for p in (args.paper, args.project, args.config))
            )):
                raise ValueError(f"Uygun olmayan rapor yolu: {target}")
        if snapshot.exists() or snapshot.is_symlink():
            if snapshot.is_symlink() or snapshot.read_bytes() != canonical.encode("utf-8"):
                raise ValueError("Önceki config kaydının içeriği hash ile uyuşmuyor.")
        else:
            with TemporaryDirectory(dir=directory) as temp:
                saved = Path(temp) / snapshot.name
                saved.write_text(canonical, encoding="utf-8")
                saved.replace(snapshot)

        phase = "claim çıkarımı"
        client, was_hit = _client_for(record["extraction"], directory / "cache")
        claims = run_paper_claim_pipeline(paper, client=client, config_record=record, was_cache_hit=was_hit)
        phase = "karşılaştırma"
        comparison = record["comparison"]
        client, was_hit = _client_for(comparison, directory / "cache")
        report = run_comparison_pipeline(
            project, paper, claims, client=client, config_record=record, was_cache_hit=was_hit,
            model=comparison["model"], settings=comparison["settings"],
            rerank_top_k=args.rerank_top_k,
        )
        phase = "Markdown render"
        markdown = render_markdown(report, project)
        phase = "rapor yazımı"
        _publish_reports(directory, report.model_dump_json(indent=2) + "\n", markdown)
    except Exception as exc:
        message = str(exc)
        if key:
            message = message.replace(key, "[gizli]")
        print(f"Hata ({phase}): {message}", file=sys.stderr)
        return 1
    for name in REPORT_NAMES:
        print(directory / name)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("rcc.paper_claim_pipeline").setLevel(logging.INFO)
    raise SystemExit(main())

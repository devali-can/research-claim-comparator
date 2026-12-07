"""Doğrulanmış rapor ve proje JSON'larından Markdown dosyası üretir."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import ValidationError

from rcc.contracts.comparison import ComparisonReport
from rcc.contracts.project import ResearchProject
from rcc.report import render_markdown


def _write_markdown(output: Path, markdown: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent,
            prefix=f".{output.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(markdown)
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="ComparisonReport JSON dosyası")
    parser.add_argument("--project", type=Path, required=True, help="ResearchProject JSON dosyası")
    parser.add_argument("--output", type=Path, required=True, help="Üretilecek Markdown dosyası")
    args = parser.parse_args(argv)

    try:
        report_path = args.report.resolve(strict=True)
        project_path = args.project.resolve(strict=True)
        output = args.output.resolve()
        for source in (report_path, project_path):
            if output == source or (output.exists() and output.samefile(source)):
                raise ValueError("Çıktı yolu rapor veya proje girdisinin üzerine yazamaz.")

        try:
            report = ComparisonReport.model_validate_json(report_path.read_text(encoding="utf-8"))
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_url=False)[0]
            field = ".".join(str(part) for part in error["loc"]) or "JSON"
            raise ValueError(f"Rapor JSON'u geçersiz ({field}): {error['msg']}") from exc
        try:
            project = ResearchProject.model_validate_json(project_path.read_text(encoding="utf-8"))
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_url=False)[0]
            field = ".".join(str(part) for part in error["loc"]) or "JSON"
            raise ValueError(f"Proje JSON'u geçersiz ({field}): {error['msg']}") from exc

        markdown = render_markdown(report, project)
        _write_markdown(output, markdown)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Hata: Markdown raporu üretilemedi: {exc}", file=sys.stderr)
        return 1

    print(f"Markdown raporu yazıldı: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

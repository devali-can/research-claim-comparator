"""Parse local, text-based PDFs with Docling, without OCR or generative models."""

import re
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from math import isfinite
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import HeadingHierarchyOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import (
    ContentLayer,
    CoordOrigin as DoclingCoordOrigin,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    SectionHeaderItem,
    TableItem,
    TextItem,
)

from rcc.contracts.common import BlockKind, CoordOrigin, Language
from rcc.contracts.paper import BBox, PaperBlock, ParsedPaper
from rcc.text_utils import normalize_text


def _heading_name(text: str) -> str:
    """Ignore a section number only when comparing known heading names."""
    return re.sub(
        r"^\s*(?:\d+(?:\.\d+)*\.?|[IVXLCDM]+[.)])\s+", "", text
    ).strip().rstrip(":").casefold()


def _boxes(item: DocItem, document: DoclingDocument, warnings: list[str]) -> list[BBox]:
    boxes: list[BBox] = []
    origins: dict[DoclingCoordOrigin, CoordOrigin] = {
        DoclingCoordOrigin.BOTTOMLEFT: "bottom_left",
        DoclingCoordOrigin.TOPLEFT: "top_left",
    }
    for provenance in item.prov:
        page = document.pages.get(provenance.page_no)
        box = provenance.bbox
        origin = origins[box.coord_origin]
        x0, x1 = sorted((box.l, box.r))
        y0, y1 = sorted((box.t, box.b))
        if (
            page is None
            or page.size is None
            or not all(isfinite(v) for v in (x0, y0, x1, y1, page.size.width, page.size.height))
            or x0 >= x1
            or y0 >= y1
            or page.size.width <= 0
            or page.size.height <= 0
        ):
            warnings.append(f"No usable bounding box: {item.self_ref}, page {provenance.page_no}.")
            continue
        # Keep Docling's origin and units; sorting endpoints does not flip the axes.
        boxes.append(BBox(
            page=provenance.page_no,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            page_width=page.size.width,
            page_height=page.size.height,
            coord_origin=origin,
        ))
    return boxes


def parse_pdf(pdf_path: Path, *, language: Language) -> ParsedPaper:
    """Return validated blocks in Docling reading order; IDs restart on each page.

    The exact bytes sent to Docling determine paper_id (contract section 1).
    Heading/title text is retained as paragraph blocks because BlockKind has no
    heading kind. A block spanning pages is anchored to its first provenance;
    every bounding box retains its own actual page number.
    """
    if language not in ("tr", "en", "other"):
        raise ValueError("language must be 'tr', 'en' or 'other'.")
    pdf_bytes = pdf_path.read_bytes()

    options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
        do_code_enrichment=False,
        do_formula_enrichment=False,
        do_picture_classification=False,
        do_picture_description=False,
        do_chart_extraction=False,
        enable_remote_services=False,
        heading_hierarchy_options=HeadingHierarchyOptions(enabled=True),
    )
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )
    result = converter.convert(DocumentStream(name=pdf_path.name, stream=BytesIO(pdf_bytes)))
    if result.status != ConversionStatus.SUCCESS:
        errors = "; ".join(error.error_message for error in result.errors)
        raise ValueError(f"Docling could not fully parse the PDF ({result.status.value}): {errors}")

    document = result.document
    warnings = [error.error_message for error in result.errors]
    blocks: list[PaperBlock] = []
    counts: Counter[int] = Counter()
    sections: list[tuple[int, str]] = []
    title = None
    abstract_parts: list[str] = []
    references_names = {"references", "bibliography", "kaynakça", "kaynaklar"}
    abstract_names = {"abstract", "özet", "ozet"}
    kinds: dict[DocItemLabel, BlockKind] = {
        DocItemLabel.CAPTION: "figure_caption",
        DocItemLabel.FORMULA: "equation",
        DocItemLabel.LIST_ITEM: "list",
    }

    # Include furniture (headers/footers) and captions nested under pictures.
    for item, _ in document.iterate_items(
        traverse_pictures=True, included_content_layers=set(ContentLayer)
    ):
        if isinstance(item, TableItem):
            text = normalize_text(item.export_to_markdown(doc=document))
            kind: BlockKind = "table"
        elif isinstance(item, TextItem):
            # Docling's sanitized `text` may strip whitespace from `orig`.
            text = normalize_text(item.orig)
            kind = kinds.get(item.label, "paragraph")
            if (
                item.label == DocItemLabel.CAPTION
                and item.parent is not None
                and isinstance(item.parent.resolve(document), TableItem)
            ):
                kind = "paragraph"
        else:
            continue
        if not text.strip():
            continue

        is_heading = isinstance(item, SectionHeaderItem)
        if is_heading:
            while sections and sections[-1][0] >= item.level:
                sections.pop()
            sections.append((item.level, text))
        if item.label == DocItemLabel.TITLE and title is None:
            title = text

        section_path = [heading for _, heading in sections]
        in_references = item.label == DocItemLabel.REFERENCE or any(
            _heading_name(heading) in references_names for heading in section_path
        )
        if not is_heading and any(_heading_name(h) in abstract_names for h in section_path):
            abstract_parts.append(text)

        if not item.prov:
            warnings.append(f"Skipped text without a page provenance: {item.self_ref}.")
            continue
        page = item.prov[0].page_no
        if page not in document.pages:
            raise ValueError(f"Docling returned an unknown page {page} for {item.self_ref}.")
        if any(prov.page_no != page for prov in item.prov):
            warnings.append(f"Block {item.self_ref} spans pages; anchored to page {page}.")
        counts[page] += 1
        blocks.append(PaperBlock(
            block_id=f"p{page}-b{counts[page]}",
            page=page,
            section_path=section_path,
            kind=kind,
            text=text,
            in_references=in_references,
            boxes=_boxes(item, document, warnings),
        ))

    if not blocks:
        raise ValueError("PDF contains no extractable text blocks; OCR is disabled.")
    for page in range(1, result.input.page_count + 1):
        if not counts[page]:
            warnings.append(f"No extractable text on page {page}; OCR is disabled.")
    return ParsedPaper(
        schema_version="0.1",
        paper_id=sha256(pdf_bytes).hexdigest(),
        title=title,
        abstract="\n\n".join(abstract_parts) if abstract_parts else None,
        language=language,
        page_count=result.input.page_count,
        blocks=blocks,
        parser=f"docling=={version('docling')}",
        warnings=warnings,
    )

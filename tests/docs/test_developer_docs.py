import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "docs"
MAIN_DOC = DOCS_DIR / "developer-main-ru.md"
INDEX_HTML = DOCS_DIR / "index.html"
REFERENCE_DIR = DOCS_DIR / "reference"
REPORT_JSON = REFERENCE_DIR / "report.json"
MISSING_MD = REFERENCE_DIR / "_missing_docstrings.md"
GEN_LOG = DOCS_DIR / "generation.log"


def _parse_front_matter(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n"):
        raise AssertionError("Front matter must start with '---' line")
    lines = text.splitlines()
    data: dict[str, object] = {}
    key: str | None = None
    body_start = 0
    for idx, raw in enumerate(lines[1:], start=1):
        if raw.strip() == "---":
            body_start = idx + 1
            break
        if raw.startswith("  - "):
            if key is None:
                raise AssertionError("List item encountered before key definition")
            data.setdefault(key, []).append(raw[4:].strip().strip('"'))
            continue
        if ":" in raw:
            key, value = raw.split(":", 1)
            key = key.strip()
            value = value.strip()
            if value:
                data[key] = value.strip('"')
            else:
                data[key] = []
        elif raw.strip():
            raise AssertionError(f"Unexpected front matter line: {raw}")
    body = "\n".join(lines[body_start:])
    return data, body


def test_main_doc_sections():
    text = MAIN_DOC.read_text(encoding="utf-8")
    metadata, body = _parse_front_matter(text)

    assert metadata.get("title") == "Главный обзор разработческой документации"
    assert metadata.get("menu_item") == "developer-main"
    assert metadata.get("menu_reference") == "docs/menu.json"
    sources = metadata.get("sources") or []
    assert "Project_Architecture_Blueprint.md" in sources
    assert "Project_Folders_Structure_Blueprint.md" in sources

    for heading in ["## Обзор", "## Меню", "## Регламент поддержки документации", "## Источники"]:
        assert heading in body
    assert "```mermaid" in body
    assert "Последняя ревизия" in body


def test_index_contains_developer_section():
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "Разработческая документация" in html
    assert "<!-- обновлено 2025-09-29 Codex -->" in html
    for href in [
        "developer-main-ru.html",
        "developer-api-ru.html",
        "developer-core-ru.html",
        "developer-model-ru.html",
        "developer-services-ru.html",
        "reference/index.html",
    ]:
        assert href in html


def test_docs_generation_target():
    env = os.environ.copy()
    env.setdefault("DOCS_AUTHOR", "pytest")
    if importlib.util.find_spec("pdoc") is None:
        pytest.skip("pdoc is not installed in the test environment")
    if REFERENCE_DIR.exists():
        shutil.rmtree(REFERENCE_DIR)
    try:
        subprocess.run(["make", "docs-ru-ref"], cwd=ROOT, env=env, check=True)
    except FileNotFoundError:
        raise AssertionError("Make executable not found in test environment")

    assert (REFERENCE_DIR / "index.html").exists()
    assert MISSING_MD.exists()
    assert REPORT_JSON.exists()

    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    assert "generated_at" in report
    modules = {entry["module"] for entry in report.get("modules", [])}
    for base in ["app.api", "app.core", "app.model", "app.services"]:
        assert any(name == base or name.startswith(f"{base}.") for name in modules)

    log_content = GEN_LOG.read_text(encoding="utf-8")
    assert "docs-ru-ref" in log_content
    assert "author=" in log_content

    missing_summary = MISSING_MD.read_text(encoding="utf-8")
    assert missing_summary.startswith("# Отчёт об отсутствующих docstring")

    for manual_page in [
        DOCS_DIR / "developer-main-ru.html",
        DOCS_DIR / "developer-api-ru.html",
        DOCS_DIR / "developer-core-ru.html",
        DOCS_DIR / "developer-model-ru.html",
        DOCS_DIR / "developer-services-ru.html",
    ]:
        assert manual_page.exists()
        html_text = manual_page.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in html_text
        if manual_page.name == "developer-main-ru.html":
            assert "class=\"mermaid\"" in html_text

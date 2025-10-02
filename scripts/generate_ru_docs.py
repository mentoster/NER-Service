#!/usr/bin/env python3
"""Generate Russian developer documentation references via pdoc."""
from __future__ import annotations

import datetime as _dt
import importlib
import importlib.util
import inspect
import json
import os
import pkgutil
import subprocess
import sys
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple, Union
import html as html_module
import re

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
REFERENCE_DIR = DOCS_DIR / "reference"
REPORT_PATH = REFERENCE_DIR / "report.json"
MISSING_MD_PATH = REFERENCE_DIR / "_missing_docstrings.md"
GEN_LOG_PATH = DOCS_DIR / "generation.log"
MODULES = ["app.api", "app.core", "app.model", "app.services"]
MANUAL_DOCS: List[Tuple[str, str]] = [
    ("developer-main-ru.md", "developer-main-ru.html"),
    ("developer-api-ru.md", "developer-api-ru.html"),
    ("developer-core-ru.md", "developer-core-ru.html"),
    ("developer-model-ru.md", "developer-model-ru.html"),
    ("developer-services-ru.md", "developer-services-ru.html"),
]


def _run_pdoc() -> None:
    if importlib.util.find_spec("pdoc") is None:
        raise RuntimeError(
            "pdoc is not installed. Install it with `pip install pdoc` before running docs-ru-ref."
        )
    if REFERENCE_DIR.exists():
        shutil.rmtree(REFERENCE_DIR)
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "pdoc",
        "--docformat",
        "google",
        "--output-directory",
        str(REFERENCE_DIR),
        *MODULES,
    ]
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


Metadata = Dict[str, Union[str, List[str]]]


def _render_manual_docs() -> None:
    try:
        import markdown  # type: ignore
    except ImportError as exc:  # pragma: no cover - defensive guard
        raise RuntimeError(
            "markdown package is not installed. Install it with `pip install markdown`."
        ) from exc

    for source_name, target_name in MANUAL_DOCS:
        source_path = DOCS_DIR / source_name
        target_path = DOCS_DIR / target_name
        if not source_path.exists():
            continue
        metadata, body = _parse_front_matter(source_path.read_text(encoding="utf-8"))
        md = markdown.Markdown(
            extensions=["fenced_code", "tables", "toc"],
            output_format="html5",
        )
        rendered = md.convert(body)
        rendered = _convert_mermaid_blocks(rendered)
        toc_tokens = getattr(md, "toc_tokens", [])
        fallback_title = toc_tokens[0].get("name", "Документация") if toc_tokens else "Документация"
        title = _meta_str(metadata, "title", fallback_title)
        last_reviewed = _meta_str(metadata, "last_reviewed", "N/A")
        owner = _meta_str(metadata, "owner", "Команда")
        page_id = _meta_str(metadata, "menu_item", Path(source_name).stem)
        html = _wrap_manual_html(rendered, title, last_reviewed, owner, page_id)
        target_path.write_text(html, encoding="utf-8")


def _parse_front_matter(raw: str) -> Tuple[Metadata, str]:
    if not raw.startswith("---\n"):
        return {}, raw
    lines = raw.splitlines()
    data: Metadata = {}
    key: str | None = None
    body_start = 0
    for idx, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body_start = idx + 1
            break
        if line.startswith("  - ") and key:
            value = line[4:].strip().strip('"')
            existing = data.get(key)
            if existing is None:
                data[key] = [value]
            elif isinstance(existing, list):
                existing.append(value)
            elif isinstance(existing, str) and existing:
                data[key] = [existing, value]
            else:
                data[key] = [value]
            continue
        if ":" in line:
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip().strip('"')
            data[key] = value
    body = "\n".join(lines[body_start:])
    return data, body


def _meta_str(metadata: Metadata, key: str, default: str) -> str:
    value = metadata.get(key)
    if value is None:
        return default
    if isinstance(value, list):
        return value[0] if value else default
    return value or default


def _convert_mermaid_blocks(html: str) -> str:
    pattern = re.compile(r"<pre><code class=\"language-mermaid\">(.*?)</code></pre>", re.DOTALL)

    def _replace(match: re.Match[str]) -> str:
        content = html_module.unescape(match.group(1))
        return f"<div class=\"mermaid\">{content}</div>"

    return pattern.sub(_replace, html)


def _wrap_manual_html(content: str, title: str, last_reviewed: str, owner: str, page_id: str) -> str:
    meta_line = f"Обновлено {last_reviewed}. Ответственный: {owner}."
    return f"""<!DOCTYPE html>
<html lang=\"ru\">
<head>
  <meta charset=\"UTF-8\">
  <title>{title}</title>
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; padding: 0; background: #f3f6fb; color: #102a43; }}
    header {{ background: #1864ab; color: #fff; padding: 1.8rem 3rem; }}
    header h1 {{ margin: 0 0 0.5rem; }}
    header p {{ margin: 0; opacity: 0.85; }}
    header nav ul {{ list-style: none; padding: 0; margin: 0.9rem 0 0; display: flex; gap: 1rem; flex-wrap: wrap; }}
    header nav a {{ color: #e7f5ff; text-decoration: none; font-weight: 600; }}
    header nav a:hover {{ text-decoration: underline; }}
    main {{ padding: 2.5rem 3rem; max-width: 1100px; margin: 0 auto; }}
    section {{ background: #fff; border-radius: 10px; padding: 1.8rem; margin-bottom: 1.8rem; box-shadow: 0 14px 32px rgba(16, 42, 67, 0.08); }}
    h1, h2, h3, h4 {{ color: #1864ab; }}
    pre {{ background: #0f172a; color: #f8fbff; padding: 1rem; border-radius: 8px; overflow: auto; font-size: 0.95rem; }}
    code {{ background: #e6f1ff; padding: 0.15rem 0.35rem; border-radius: 4px; color: #0a3d73; }}
    pre code {{ background: transparent; color: inherit; padding: 0; display: block; white-space: pre; }}
    ul li {{ margin-bottom: 0.45rem; }}
    table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
    th, td {{ border: 1px solid #d0d7de; padding: 0.65rem; text-align: left; }}
    th {{ background: #edf2ff; }}
    .mermaid {{ background: #fff; border-radius: 8px; padding: 1rem; box-shadow: 0 8px 20px rgba(16, 42, 67, 0.08); margin-bottom: 1.2rem; }}
    .mermaid svg {{ max-width: 100%; }}
    footer {{ text-align: center; padding: 2rem 1rem; font-size: 0.9rem; color: #486581; }}
  </style>
  <script defer src=\"app.js\"></script>
  <script type=\"module\">
    import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
    mermaid.initialize({{ startOnLoad: true, theme: 'default' }});
  </script>
</head>
<body data-page=\"{page_id}\">
  <div class=\"config-error\" data-role=\"config-error\" hidden></div>
  <header>
    <h1>{title}</h1>
    <p>{meta_line}</p>
    <nav>
      <ul>
        <li><a href=\"index.html\">Центр документации</a></li>
        <li><a href=\"developer-main-ru.html\">Главный обзор</a></li>
        <li><a href=\"developer-api-ru.html\">API слой</a></li>
        <li><a href=\"developer-core-ru.html\">Core слой</a></li>
        <li><a href=\"developer-model-ru.html\">Модельный слой</a></li>
        <li><a href=\"developer-services-ru.html\">Сервисный слой</a></li>
        <li><a href=\"reference/index.html\">pdoc-справочник</a></li>
      </ul>
    </nav>
  </header>
  <main>
    {content}
  </main>
  <footer>
    <p>Документация сервиса Hackathon NER • {last_reviewed}</p>
  </footer>
</body>
</html>
"""


def _iter_modules() -> Iterable[str]:
    for base in MODULES:
        try:
            module = importlib.import_module(base)
        except Exception as exc:
            yield from _record_import_error(base, exc)
            continue
        yield module.__name__
        if hasattr(module, "__path__"):
            for finder, name, ispkg in pkgutil.walk_packages(module.__path__, module.__name__ + "."):
                try:
                    importlib.import_module(name)
                except Exception as exc:
                    yield from _record_import_error(name, exc)
                    continue
                yield name


def _record_import_error(name: str, exc: Exception) -> Iterable[str]:
    _IMPORT_ERRORS[name] = str(exc)
    return [name]


def _collect_missing() -> Dict[str, List[str]]:
    missing: Dict[str, List[str]] = {}
    for module_name in sorted(_DISCOVERED_MODULES):
        if module_name in _IMPORT_ERRORS:
            missing[module_name] = [f"<import failed: {_IMPORT_ERRORS[module_name]}>"]
            continue
        module = sys.modules.get(module_name)
        if module is None:
            try:
                module = importlib.import_module(module_name)
            except Exception as exc:
                _IMPORT_ERRORS[module_name] = str(exc)
                missing[module_name] = [f"<import failed: {exc}>"]
                continue
        entries = _missing_for_module(module)
        if entries:
            missing[module_name] = entries
    return missing


def _missing_for_module(module) -> List[str]:
    results: List[str] = []
    for name, obj in inspect.getmembers(module):
        if name.startswith("_"):
            continue
        if inspect.isclass(obj):
            if obj.__module__ != module.__name__:
                continue
            if not inspect.getdoc(obj):
                results.append(f"{module.__name__}.{obj.__name__}")
            results.extend(_missing_for_class(obj, module.__name__))
        elif inspect.isfunction(obj) or inspect.iscoroutinefunction(obj):
            if obj.__module__ != module.__name__:
                continue
            if not inspect.getdoc(obj):
                results.append(f"{module.__name__}.{obj.__name__}")
    return sorted(set(results))


def _missing_for_class(cls, module_name: str) -> List[str]:
    items: List[str] = []
    for name, member in inspect.getmembers(cls):
        if name.startswith("_"):
            continue
        if inspect.isfunction(member) or inspect.ismethod(member) or inspect.iscoroutinefunction(member):
            if getattr(member, "__module__", module_name) != module_name:
                continue
            qualname = getattr(member, "__qualname__", f"{cls.__name__}.{name}")
            if not inspect.getdoc(member):
                items.append(f"{module_name}.{qualname}")
    return items


def _write_missing_markdown(missing: Dict[str, List[str]], generated_at: str) -> None:
    lines = ["# Отчёт об отсутствующих docstring", "", f"Сгенерировано: {generated_at}", ""]
    for module_name in sorted(missing):
        lines.append(f"## {module_name}")
        for item in sorted(missing[module_name]):
            lines.append(f"- {item}")
        lines.append("")
    MISSING_MD_PATH.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _write_report_json(missing: Dict[str, List[str]], generated_at: str) -> None:
    modules_report = []
    seen: Set[str] = set()
    for module_name in sorted(_DISCOVERED_MODULES):
        if module_name in seen:
            continue
        seen.add(module_name)
        record = {
            "module": module_name,
            "objects_without_doc": missing.get(module_name, []),
        }
        if module_name in _IMPORT_ERRORS:
            record["import_error"] = _IMPORT_ERRORS[module_name]
        modules_report.append(record)
    payload = {
        "generated_at": generated_at,
        "modules": modules_report,
    }
    REPORT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _append_generation_log(generated_at: str, total_missing: int) -> None:
    author = os.getenv("DOCS_AUTHOR", "Codex")
    line = f"{generated_at} docs-ru-ref author={author} missing={total_missing}\n"
    with GEN_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line)


def main() -> None:
    timestamp = _dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    _run_pdoc()
    _render_manual_docs()
    missing = _collect_missing()
    _write_missing_markdown(missing, timestamp)
    _write_report_json(missing, timestamp)
    total_missing = sum(len(values) for values in missing.values())
    _append_generation_log(timestamp, total_missing)


_DISCOVERED_MODULES: Set[str] = set()
_IMPORT_ERRORS: Dict[str, str] = {}


if __name__ == "__main__":
    for module_name in _iter_modules():
        _DISCOVERED_MODULES.add(module_name)
    main()

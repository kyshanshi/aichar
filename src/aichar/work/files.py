"""Workspace file helpers: path validation and text extraction.

Standing rules: only create, read, and delete inside the workspace; never touch outside paths or execute incoming files."""
from __future__ import annotations

import re
from pathlib import Path

_BAD_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def inside(path: str | Path, root: str | Path) -> bool:
    """Check whether path stays inside workspace root after resolving '..' and symlinks."""
    try:
        p, r = Path(path).resolve(), Path(root).resolve()
    except OSError:
        return False
    return p == r or r in p.parents


def safe_name(name: str, default: str = "file") -> str:
    """Sanitize a filename by removing path separators and Windows-illegal characters, and enforce length limit."""
    name = _BAD_NAME.sub("_", name).strip(" .")
    return (name or default)[:80]


def unique_path(folder: Path, name: str) -> Path:
    """Avoid overwriting existing files by appending (2), (3), etc."""
    p = folder / name
    stem, suf, n = p.stem, p.suffix, 2
    while p.exists():
        p = folder / f"{stem}({n}){suf}"
        n += 1
    return p


# Extensions read as plain text
TEXT_TYPES = (".txt", ".md", ".csv", ".json", ".log", ".py", ".js", ".ts", ".java", ".c", ".cpp", ".h", ".cs", ".go",
              ".rs", ".html", ".htm", ".css", ".xml", ".yaml", ".yml", ".ini", ".toml", ".sql", ".sh", ".bat", ".ps1",
              ".srt", ".lrc", ".tex", ".rtf")


def read_text(path: str | Path, max_chars: int = 20000) -> str:
    """Extract text from a file (txt/md/csv/json, docx, pptx, xlsx, pdf); returns empty string if unreadable. Read-only, never executes anything."""
    p = Path(path)
    suf = p.suffix.lower()
    try:
        if suf in TEXT_TYPES:
            raw = p.read_bytes()[: max_chars * 4]
            for enc in ("utf-8-sig", "cp1252"):
                try:
                    text = raw.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                text = raw.decode("utf-8", errors="replace")
        elif suf == ".docx":
            import docx
            d = docx.Document(str(p))
            parts = [para.text for para in d.paragraphs if para.text.strip()]
            for t in d.tables:
                for row in t.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
            text = "\n".join(parts)
        elif suf == ".pptx":
            from pptx import Presentation
            prs = Presentation(str(p))
            parts = []
            for i, slide in enumerate(prs.slides, 1):
                lines = [sh.text_frame.text for sh in slide.shapes if getattr(sh, "has_text_frame", False)
                         and sh.text_frame.text.strip()]
                parts.append(f"[Page {i}] " + "\n".join(lines))
            text = "\n".join(parts)
        elif suf == ".xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
            parts = []
            for ws in wb.worksheets:
                parts.append(f"[Sheet {ws.title}]")
                for row in ws.iter_rows(values_only=True):
                    if any(v is not None for v in row):
                        parts.append(" | ".join("" if v is None else str(v) for v in row))
                    if sum(len(x) for x in parts) > max_chars:
                        break
            wb.close()
            text = "\n".join(parts)
        elif suf == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(p))
            parts = []
            for page in reader.pages:
                parts.append(page.extract_text() or "")
                if sum(len(x) for x in parts) > max_chars:
                    break
            text = "\n".join(parts)
        else:
            return ""
    except Exception:
        return ""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:max_chars]

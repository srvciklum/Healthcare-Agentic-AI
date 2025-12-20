import os
import json
import re
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

# Optional: load .env if you use it
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# ----------------- LOGGING -----------------
logger = logging.getLogger("extract_metadata")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())


# ----------------- SETTINGS -----------------

@dataclass(frozen=True)
class MetadataSettings:
    project_root: Path
    docs_dir: Path
    output_dir: Path


def load_settings() -> MetadataSettings:
    project_root = Path(__file__).resolve().parent

    docs_dir = Path(os.getenv("DOCS_DIR", str(project_root / "Documents")))  # default matches your other file
    output_dir = Path(os.getenv("METADATA_DIR", str(project_root / "metadata")))

    return MetadataSettings(project_root=project_root, docs_dir=docs_dir, output_dir=output_dir)


SETTINGS = load_settings()


# ----------------- SAFE FILE OPS -----------------

def read_file_text(path: Path) -> Optional[str]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.exception("Failed to read %s: %s", path, e)
        return None


def write_json(path: Path, data: Any) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        logger.exception("Failed to write JSON %s: %s", path, e)
        return False


# ----------------- EXTRACTION -----------------

def extract_title(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return ""


def extract_document_control_field(text: str, field_name: str) -> str:
    pattern = rf"{re.escape(field_name)}\s*:\s*(.+)$"
    for line in text.splitlines():
        try:
            match = re.search(pattern, line.strip(), flags=re.IGNORECASE)
            if match:
                return match.group(1).strip()
        except re.error as e:
            logger.warning("Regex error extracting %s: %s", field_name, e)
            return ""
    return ""


def extract_purpose_section(text: str) -> str:
    lines = text.splitlines()
    purpose_lines: List[str] = []
    inside_purpose = False

    for line in lines:
        stripped = line.strip()

        if stripped.lower().startswith("##") and "purpose" in stripped.lower():
            inside_purpose = True
            continue

        if inside_purpose and stripped.startswith("## "):
            break

        if inside_purpose:
            purpose_lines.append(stripped)

    summary = " ".join(purpose_lines).strip()
    return summary[:500]


def build_keywords(title: str, department: str, doc_type: str) -> List[str]:
    raw_words: List[str] = []

    for part in [title, department, doc_type]:
        if part:
            raw_words.extend(re.split(r"\W+", part))

    cleaned: List[str] = []
    for w in raw_words:
        w = w.strip().lower()
        if len(w) >= 3:
            cleaned.append(w)

    seen = set()
    result: List[str] = []
    for w in cleaned:
        if w not in seen:
            seen.add(w)
            result.append(w)

    return result


def extract_metadata_from_file(path: Path, doc_index: int) -> Optional[Dict[str, Any]]:
    text = read_file_text(path)
    if text is None:
        return None

    doc_id = f"DOC_{doc_index:03d}"

    title = extract_title(text) or path.stem
    version = extract_document_control_field(text, "Version")
    effective_date = extract_document_control_field(text, "Effective Date")
    department = extract_document_control_field(text, "Department")
    doc_type = extract_document_control_field(text, "Document Type")
    summary = extract_purpose_section(text)
    keywords = build_keywords(title, department, doc_type)

    return {
        "doc_id": doc_id,
        "file_name": path.name,
        "title": title,
        "department": department,
        "doc_type": doc_type,
        "version": version,
        "effective_date": effective_date,
        "summary": summary,
        "keywords": keywords,
    }


# ----------------- MAIN -----------------

def run(settings: MetadataSettings = SETTINGS) -> int:
    settings.output_dir.mkdir(parents=True, exist_ok=True)

    if not settings.docs_dir.exists():
        logger.error("Docs directory not found: %s", settings.docs_dir)
        return 0

    txt_files = sorted(settings.docs_dir.glob("*.txt"))
    if not txt_files:
        logger.warning("No .txt files found in %s", settings.docs_dir)
        return 0

    metadata_list: List[Dict[str, Any]] = []

    for idx, file_path in enumerate(txt_files, start=1):
        logger.info("Processing: %s", file_path.name)

        md = extract_metadata_from_file(file_path, doc_index=idx)
        if md is None:
            logger.warning("Skipping %s due to read/extract error.", file_path.name)
            continue

        metadata_list.append(md)

        out_file = settings.output_dir / f"{md['doc_id']}.json"
        if not write_json(out_file, md):
            logger.warning("Failed to write individual metadata file: %s", out_file)

    all_meta_path = settings.output_dir / "all_metadata.json"
    if not write_json(all_meta_path, metadata_list):
        logger.error("Failed to write combined metadata file: %s", all_meta_path)
        return 0

    logger.info("Done. Wrote %d metadata files to: %s", len(metadata_list), settings.output_dir)
    return len(metadata_list)


def main():
    count = run()
    print(f"Metadata files created: {count}")


if __name__ == "__main__":
    main()

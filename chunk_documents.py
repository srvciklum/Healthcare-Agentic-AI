import os
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

# Optional: load .env if you use it
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# ----------------- LOGGING -----------------
logger = logging.getLogger("chunk_documents")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())


# ----------------- SETTINGS -----------------

@dataclass(frozen=True)
class ChunkSettings:
    project_root: Path
    docs_dir: Path
    metadata_dir: Path
    chunks_dir: Path
    all_metadata_file: Path


def load_settings() -> ChunkSettings:
    project_root = Path(__file__).resolve().parent

    docs_dir = Path(os.getenv("DOCS_DIR", str(project_root / "Documents")))
    metadata_dir = Path(os.getenv("METADATA_DIR", str(project_root / "metadata")))
    chunks_dir = Path(os.getenv("CHUNKS_DIR", str(project_root / "chunks")))
    all_metadata_file = Path(os.getenv("ALL_METADATA_FILE", str(metadata_dir / "all_metadata.json")))

    return ChunkSettings(
        project_root=project_root,
        docs_dir=docs_dir,
        metadata_dir=metadata_dir,
        chunks_dir=chunks_dir,
        all_metadata_file=all_metadata_file,
    )


SETTINGS = load_settings()


# ----------------- FILE OPS (SAFE) -----------------

def read_file_text(path: Path) -> Optional[str]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.exception("Failed to read file %s: %s", path, e)
        return None


def write_text_file(path: Path, content: str) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            f.write(content)
        return True
    except Exception as e:
        logger.exception("Failed to write file %s: %s", path, e)
        return False


def load_json(path: Path) -> Optional[Any]:
    try:
        if not path.exists():
            logger.error("JSON file not found: %s", path)
            return None
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.exception("Failed to load JSON %s: %s", path, e)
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


# ----------------- PARSING -----------------

def split_into_sections(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Split document into (section_title, section_body) pairs based on lines starting with '## '.
    Returns:
        doc_title: document title (from '# ' line)
        sections: list of (section_title, section_body)
    """
    lines = text.splitlines()

    doc_title = ""
    sections: List[Tuple[str, str]] = []

    current_section_title: Optional[str] = None
    current_lines: List[str] = []

    for line in lines:
        stripped = line.strip()

        # Document title
        if stripped.startswith("# ") and not doc_title:
            doc_title = stripped[2:].strip()
            continue

        # Section heading
        if stripped.startswith("## "):
            if current_section_title is not None:
                section_body = "\n".join(current_lines).strip()
                sections.append((current_section_title, section_body))

            current_section_title = stripped[3:].strip()
            current_lines = []
        else:
            if current_section_title is not None:
                current_lines.append(line)

    if current_section_title is not None:
        section_body = "\n".join(current_lines).strip()
        sections.append((current_section_title, section_body))

    if not sections:
        sections = [("Full Document", text)]

    return doc_title, sections


def load_document_metadata(settings: ChunkSettings) -> Dict[str, Dict[str, Any]]:
    """
    Load all_metadata.json and index by file_name for quick lookup.
    Safe fallback: empty dict.
    """
    all_meta = load_json(settings.all_metadata_file)
    if not all_meta:
        return {}

    if not isinstance(all_meta, list):
        logger.error("all_metadata.json must be a JSON array. Got: %s", type(all_meta))
        return {}

    by_file_name: Dict[str, Dict[str, Any]] = {}
    for md in all_meta:
        try:
            file_name = md["file_name"]
            by_file_name[file_name] = md
        except Exception as e:
            logger.warning("Skipping invalid metadata entry: %s (error=%s)", md, e)

    return by_file_name


# ----------------- MAIN -----------------

def process_documents(settings: ChunkSettings = SETTINGS) -> int:
    """
    Processes documents and writes chunks + chunks_metadata.json.
    Returns number of chunks created.
    """
    settings.chunks_dir.mkdir(parents=True, exist_ok=True)

    if not settings.docs_dir.exists():
        logger.error("Documents directory not found: %s", settings.docs_dir)
        return 0

    metadata_by_file = load_document_metadata(settings)
    if not metadata_by_file:
        logger.warning("No metadata loaded. Documents may be skipped due to missing metadata.")

    txt_files = sorted(settings.docs_dir.glob("*.txt"))
    if not txt_files:
        logger.warning("No .txt files found in %s", settings.docs_dir)
        return 0

    all_chunks: List[Dict[str, Any]] = []

    for file_path in txt_files:
        file_name = file_path.name
        logger.info("Processing document: %s", file_name)

        doc_meta = metadata_by_file.get(file_name)
        if not doc_meta:
            logger.warning("No metadata found for file %s; skipping.", file_name)
            continue

        doc_id = doc_meta.get("doc_id")
        if not doc_id:
            logger.warning("Metadata missing doc_id for file %s; skipping.", file_name)
            continue

        text = read_file_text(file_path)
        if text is None:
            logger.warning("Could not read document %s; skipping.", file_name)
            continue

        doc_title, sections = split_into_sections(text)
        if not doc_title:
            doc_title = doc_meta.get("title") or file_name

        for idx, (section_title, section_body) in enumerate(sections, start=1):
            chunk_id = f"{doc_id}_CHUNK_{idx:03d}"
            chunk_text = f"# {doc_title}\n## {section_title}\n\n{section_body}\n".strip()

            chunk_file_name = f"{chunk_id}.txt"
            chunk_file_path = settings.chunks_dir / chunk_file_name

            ok = write_text_file(chunk_file_path, chunk_text + "\n")
            if not ok:
                logger.warning("Failed to write chunk file for %s; skipping chunk.", chunk_id)
                continue

            chunk_record = {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "file_name": file_name,
                "chunk_file": chunk_file_name,
                "title": doc_title,
                "section_title": section_title,
                "section_index": idx,
                "department": doc_meta.get("department", ""),
                "doc_type": doc_meta.get("doc_type", ""),
                "version": doc_meta.get("version", ""),
                "effective_date": doc_meta.get("effective_date", ""),
                "text": chunk_text,
            }
            all_chunks.append(chunk_record)

    chunks_meta_path = settings.chunks_dir / "chunks_metadata.json"
    ok = write_json(chunks_meta_path, all_chunks)
    if not ok:
        logger.error("Failed to write chunks_metadata.json")
        return 0

    logger.info("Total chunks created: %d", len(all_chunks))
    logger.info("Chunks directory: %s", settings.chunks_dir)
    logger.info("Chunks metadata: %s", chunks_meta_path)

    return len(all_chunks)


def main():
    created = process_documents()
    print(f"Total chunks created: {created}")


if __name__ == "__main__":
    main()

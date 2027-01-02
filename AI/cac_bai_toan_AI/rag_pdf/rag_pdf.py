from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import load_npz, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

INDEX_VERSION = 1
DEFAULT_DOCUMENTS = Path(__file__).resolve().parent / "documents"
DEFAULT_INDEX = (
    Path(__file__).resolve().parents[2]
    / "model_AI"
    / "artifacts"
    / "rag_pdf_index"
)
WORD_PATTERN = re.compile(r"(?u)\b\w+\b")


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    text: str


def split_into_chunks(
    text: str,
    source: str,
    page: int,
    chunk_words: int = 220,
    overlap_words: int = 40,
) -> list[Chunk]:
    if chunk_words < 1:
        raise ValueError("chunk_words phải lớn hơn 0.")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words phải từ 0 đến nhỏ hơn chunk_words.")

    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(Chunk(source=source, page=page, text=" ".join(words[start:end])))
        if end == len(words):
            break
        start = end - overlap_words
    return chunks


def _read_documents(documents_dir: Path) -> list[Chunk]:
    if not documents_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục tài liệu: {documents_dir}")

    documents: list[Chunk] = []
    supported_files = sorted(
        path for path in documents_dir.rglob("*") if path.suffix.lower() in {".pdf", ".txt"}
    )
    for path in supported_files:
        relative_source = path.relative_to(documents_dir).as_posix()
        if path.suffix.lower() == ".txt":
            pages = [(1, path.read_text(encoding="utf-8"))]
        else:
            try:
                from pypdf import PdfReader
            except ImportError as exc:
                raise RuntimeError(
                    "Để đọc PDF, hãy cài dependencies bằng "
                    "`python -m pip install -r AI/cac_bai_toan_AI/rag_pdf/requirements.txt`."
                ) from exc
            reader = PdfReader(str(path))
            pages = [
                (page_number, page.extract_text() or "")
                for page_number, page in enumerate(reader.pages, start=1)
            ]

        for page_number, text in pages:
            documents.extend(
                split_into_chunks(
                    text,
                    source=relative_source,
                    page=page_number,
                )
            )

    if not documents:
        raise ValueError(
            f"Không tìm thấy nội dung PDF/TXT có văn bản trong {documents_dir}. "
            "PDF scan cần OCR trước khi lập chỉ mục."
        )
    return documents


def _new_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b",
        norm="l2",
    )


def _query_ngrams(question: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", question.lower())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    words = WORD_PATTERN.findall(normalized)
    return words + [f"{left} {right}" for left, right in zip(words, words[1:])]


def build_index(
    documents_dir: Path,
    index_dir: Path,
) -> int:
    chunks = _read_documents(documents_dir)
    vectorizer = _new_vectorizer()
    try:
        vectors = vectorizer.fit_transform(chunk.text for chunk in chunks)
    except ValueError as exc:
        raise ValueError(
            "Không thể tạo chỉ mục: tài liệu không có từ/ngữ có thể tìm kiếm."
        ) from exc

    index_dir.mkdir(parents=True, exist_ok=True)
    save_npz(index_dir / "vectors.npz", vectors)
    metadata: dict[str, Any] = {
        "version": INDEX_VERSION,
        "chunks": [asdict(chunk) for chunk in chunks],
        "vocabulary": vectorizer.vocabulary_,
        "idf": vectorizer.idf_.tolist(),
    }
    (index_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False),
        encoding="utf-8",
    )
    return len(chunks)


def _load_index(index_dir: Path) -> tuple[dict[str, Any], Any]:
    metadata_path = index_dir / "metadata.json"
    vectors_path = index_dir / "vectors.npz"
    if not metadata_path.is_file() or not vectors_path.is_file():
        raise FileNotFoundError(
            f"Chưa có chỉ mục hợp lệ tại {index_dir}. Hãy chạy lệnh `index` trước."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("version") != INDEX_VERSION:
        raise ValueError("Phiên bản chỉ mục không được hỗ trợ; hãy tạo lại chỉ mục.")
    vectors = load_npz(vectors_path)
    if vectors.shape[0] != len(metadata.get("chunks", [])):
        raise ValueError("Chỉ mục bị lỗi: số vectors không khớp số đoạn văn bản.")
    return metadata, vectors


def search(
    question: str,
    index_dir: Path,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    if not question.strip():
        raise ValueError("Câu hỏi không được để trống.")
    if top_k < 1:
        raise ValueError("top_k phải lớn hơn 0.")

    metadata, vectors = _load_index(index_dir)
    vocabulary = metadata["vocabulary"]
    idf = metadata["idf"]
    counts: dict[int, int] = {}
    for term in _query_ngrams(question):
        term_id = vocabulary.get(term)
        if term_id is not None:
            counts[term_id] = counts.get(term_id, 0) + 1

    if not counts:
        return []

    query_indices = np.fromiter(counts.keys(), dtype=np.int64)
    query_values = np.fromiter(
        (counts[index] * idf[index] for index in counts),
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(query_values))
    if norm == 0:
        return []
    query_values /= norm
    scores = np.asarray(vectors[:, query_indices] @ query_values).reshape(-1)
    ranked_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for index in ranked_indices:
        score = float(scores[index])
        if score <= 0:
            continue
        results.append(
            {
                **metadata["chunks"][int(index)],
                "score": score,
            }
        )
    return results


def format_answer(results: list[dict[str, Any]]) -> str:
    if not results:
        return "Không tìm thấy thông tin phù hợp trong tài liệu đã lập chỉ mục."
    passages = []
    for result in results:
        passages.append(
            f"- {result['text']}\n"
            f"  Nguồn: {result['source']}, trang {result['page']} "
            f"(độ phù hợp {result['score']:.3f})"
        )
    return "Các đoạn liên quan trong tài liệu:\n" + "\n".join(passages)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG local: lập chỉ mục PDF/TXT và tìm đoạn có trích dẫn nguồn."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Fit retriever trên thư mục tài liệu.")
    index_parser.add_argument("--documents", type=Path, default=DEFAULT_DOCUMENTS)
    index_parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)

    ask_parser = subparsers.add_parser("ask", help="Truy xuất đoạn liên quan đến câu hỏi.")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    ask_parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.command == "ask" and args.top_k < 1:
        parser.error("--top-k phải lớn hơn 0.")
    return args


def main() -> None:
    args = parse_args()
    if args.command == "index":
        chunk_count = build_index(args.documents, args.index_dir)
        print(
            f"Đã fit TF-IDF trên {chunk_count} đoạn. "
            f"Chỉ mục được lưu tại: {args.index_dir}"
        )
    else:
        print(format_answer(search(args.question, args.index_dir, args.top_k)))


if __name__ == "__main__":
    main()

import json

import pytest

from AI.cac_bai_toan_AI.rag_pdf.rag_pdf import (
    build_index,
    format_answer,
    search,
    split_into_chunks,
)


def test_chunking_keeps_overlap_and_page_source():
    chunks = split_into_chunks(
        "one two three four five six",
        source="handbook.pdf",
        page=3,
        chunk_words=4,
        overlap_words=1,
    )

    assert [chunk.text for chunk in chunks] == ["one two three four", "four five six"]
    assert all(chunk.source == "handbook.pdf" and chunk.page == 3 for chunk in chunks)


def test_index_search_returns_grounded_chunk_and_citation(tmp_path):
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "policy.txt").write_text(
        "Nhân viên được nghỉ phép năm mười hai ngày. "
        "Bảng lương được phát vào ngày cuối tháng.",
        encoding="utf-8",
    )
    index_dir = tmp_path / "index"

    chunk_count = build_index(documents, index_dir)
    results = search("bao nhiêu ngày nghỉ phép năm", index_dir, top_k=2)
    answer = format_answer(results)

    assert chunk_count == 1
    assert results[0]["text"].startswith("Nhân viên được nghỉ phép")
    assert results[0]["source"] == "policy.txt"
    assert results[0]["page"] == 1
    assert "policy.txt, trang 1" in answer


def test_search_does_not_invent_answer_when_no_terms_match(tmp_path):
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "policy.txt").write_text("Quy trình tuyển dụng nhân viên.", encoding="utf-8")
    index_dir = tmp_path / "index"
    build_index(documents, index_dir)

    results = search("zzzxxyy qqqwww", index_dir)

    assert results == []
    assert format_answer(results).startswith("Không tìm thấy")


def test_empty_documents_and_corrupt_metadata_are_reported(tmp_path):
    documents = tmp_path / "documents"
    documents.mkdir()
    with pytest.raises(ValueError, match="Không tìm thấy nội dung"):
        build_index(documents, tmp_path / "index")

    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "metadata.json").write_text(json.dumps({"version": 999}), encoding="utf-8")
    (index_dir / "vectors.npz").write_bytes(b"")
    with pytest.raises(ValueError, match="Phiên bản chỉ mục"):
        search("câu hỏi", index_dir)


@pytest.mark.parametrize(
    ("question", "top_k"),
    [("", 1), ("câu hỏi", 0)],
)
def test_search_validates_question_and_top_k(tmp_path, question, top_k):
    with pytest.raises(ValueError):
        search(question, tmp_path / "missing", top_k=top_k)

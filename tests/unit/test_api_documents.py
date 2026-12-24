"""Tests for src/api/documents.py: the official PDF behind each chunk and the page to open it at."""
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.documents import SourcePdfs, page_map
from src.ingestion.extract import Page
from tests.unit.api_fakes import CHUNKS, engine_with
from tests.unit.test_retrieval_schema import AWARD


def _page(index, printed):
    return Page(index=index, printed_page=printed, text="")


def _config(tmp_path, **ea):
    (tmp_path / "ea.pdf").write_bytes(b"%PDF-1.4 ea")
    (tmp_path / "awards").mkdir()
    (tmp_path / "awards" / AWARD["source_file"]).write_bytes(b"%PDF-1.4 award")
    return {
        "corpus": {"raw_dir": str(tmp_path), "documents": [
            {"id": "employment_act_1955", "file": "ea.pdf", **ea},
            {"id": "not_on_disk", "file": "missing.pdf"},
        ]},
        "awards": {"raw_dir": str(tmp_path / "awards"),
                   "documents": [{"file": AWARD["source_file"], "award_number": "1806 of 2025"}]},
    }


def _pdfs(tmp_path, pages=(), **ea):
    calls = []

    def extract(doc, raw_dir):
        calls.append(doc["id"])
        return list(pages)

    return SourcePdfs(_config(tmp_path, **ea), extract=extract), calls


def test_page_map_gives_the_1_based_pdf_page_of_each_printed_page():
    # a cover without a number, then printed pages 1 and 2 on PDF pages 2 and 3
    assert page_map([_page(0, None), _page(1, 1), _page(2, 2)]) == {1: 2, 2: 3}


def test_page_map_keeps_the_first_pdf_page_and_skips_pages_before_the_body():
    # MWO style: the Malay text before body_start_page prints the same numbers as the English text
    pages = [_page(1, 2), _page(5, 2), _page(6, 3), _page(7, 3)]
    assert page_map(pages, start=5) == {2: 6, 3: 7}


def test_printed_page_is_mapped_once_per_document(tmp_path):
    pdfs, calls = _pdfs(tmp_path, pages=[_page(0, None), _page(1, 53)])
    assert pdfs.page(CHUNKS["EA1955_s59_1"]) == 2
    assert pdfs.page(CHUNKS["EA1955_s59_2"]) == 2
    assert calls == ["employment_act_1955"]


def test_pdf_index_documents_and_awards_already_give_the_pdf_page(tmp_path):
    pdfs, calls = _pdfs(tmp_path, page_numbers="pdf_index")
    assert pdfs.page(CHUNKS["EA1955_s59_1"]) == 53
    assert pdfs.page(AWARD) == 7
    assert calls == []


def test_no_page_when_unknown(tmp_path):
    pdfs, _ = _pdfs(tmp_path, pages=[_page(0, 1)])
    assert pdfs.page(CHUNKS["EA1955_s59_1"]) is None             # printed page 53 not in the PDF
    assert pdfs.page({**CHUNKS["EA1955_s59_1"], "source_page": None}) is None
    assert pdfs.page({**CHUNKS["EA1955_s59_1"], "doc_id": "nope"}) is None


def test_path_only_for_registered_files_on_disk(tmp_path):
    pdfs, _ = _pdfs(tmp_path)
    assert pdfs.path("employment_act_1955") == tmp_path / "ea.pdf"
    assert pdfs.path("ICA2025_1806") == tmp_path / "awards" / AWARD["source_file"]
    assert pdfs.path("not_on_disk") is None
    assert pdfs.path("../../etc/passwd") is None


def test_url_opens_the_pdf_at_the_page(tmp_path):
    pdfs, _ = _pdfs(tmp_path, pages=[_page(0, None), _page(1, 53)])
    assert pdfs.url(CHUNKS["EA1955_s59_1"]) == "/api/documents/employment_act_1955/pdf#page=2"
    assert pdfs.url(AWARD) == "/api/documents/ICA2025_1806/pdf#page=7"
    assert pdfs.url(CHUNKS["SBH_s59_1"]) is None                   # no file registered


def test_url_without_a_page_opens_the_first_page(tmp_path):
    pdfs, _ = _pdfs(tmp_path, pages=[])
    assert pdfs.url(CHUNKS["EA1955_s59_1"]) == "/api/documents/employment_act_1955/pdf"


def test_provision_carries_the_pdf_url(tmp_path):
    engine = engine_with()[0]
    assert engine.provision("EA1955_s59_1").pdf_url is None          # no corpus in the fake config
    engine.pdfs = _pdfs(tmp_path, pages=[_page(1, 53)])[0]
    assert engine.provision("EA1955_s59_1").pdf_url == "/api/documents/employment_act_1955/pdf#page=2"


def test_pdf_endpoint_serves_the_file_inline(tmp_path):
    engine = engine_with()[0]
    engine.pdfs = _pdfs(tmp_path)[0]
    client = TestClient(create_app(engine))
    r = client.get("/api/documents/employment_act_1955/pdf")
    assert r.status_code == 200 and r.content == b"%PDF-1.4 ea"
    assert r.headers["content-type"] == "application/pdf" and r.headers["content-disposition"] == "inline"
    assert client.get("/api/documents/not_on_disk/pdf").status_code == 404
    assert client.get("/api/documents/nope/pdf").json()["code"] == "not_found"

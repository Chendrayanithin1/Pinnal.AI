"""Citation retrieval: the verifier gate, chunking, hybrid search, and the shipped citations."""

import pytest

from pinnal.rag.citations import resolve
from pinnal.rag.corpus import Chunk, chunk_page, clean
from pinnal.rag.embed import HashEmbedder
from pinnal.rag.index import Index, tokenize
from pinnal.rag.verify import check, number_in

TABLE = ("Table 5: Maximum load (N) of different knitted fabrics construction at 10%, 15% and 20% strain\n"
         "R1 5.11±0.2 7.81±0.3 10.60±1.2 1.02±0.7 1.49±0.9 1.89±1.1")


# --- verify.check: each rule rejects what it should -------------------------------------

def test_check_accepts_exact_number_with_factor():
    r = check(TABLE, "R1 5.11±0.2 7.81±0.3", "5.11", 1 / 0.075, 5.11 / 0.075)
    assert r.ok, r.reason


def test_check_rejects_quote_not_in_passage():
    assert not check(TABLE, "R1 5.12±0.2", "5.12", 1.0, 5.12).ok


def test_check_rejects_number_not_in_quote():
    assert not check(TABLE, "R1 5.11±0.2", "7.81", 1.0, 7.81).ok


def test_check_rejects_wrong_value():
    r = check(TABLE, "R1 5.11±0.2", "5.11", 1.0, 5.2)
    assert not r.ok and "parameter is" in r.reason


def test_number_must_be_a_whole_token():
    assert number_in("5.11", "R1 5.11±0.2")
    assert not number_in("5.11", "R1 15.11±0.2")
    assert not number_in("1.0", "load 1.02 N")
    assert number_in("10", "at 10% strain")


def test_decimal_comma_only_when_declared():
    text = "1 12,19 12,46 0,0012 0,9713"
    assert not check(text, "12,19 12,46", "12,19", 1.0, 12.19).ok
    assert check(text, "12,19 12,46", "12,19", 1.0, 12.19, decimal_comma=True).ok


def test_whitespace_in_quote_is_normalised():
    assert check("load is 3.36\nN at 10%", "load is 3.36 N", "3.36", 1.0, 3.36).ok


# --- corpus and index ------------------------------------------------------------------

def test_clean_folds_ligatures_and_drops_control_chars():
    assert clean("ﬁbre\x00 load") == "fibre load"


def test_chunks_stay_on_one_page_and_cover_every_line():
    text = "\n".join(f"line {i} " + "x" * 60 for i in range(40))
    chunks = chunk_page("doc", 3, text)
    assert len(chunks) > 1 and all(c.page == 3 for c in chunks)
    joined = "\n".join(c.text for c in chunks)
    assert all(f"line {i} " in joined for i in range(40))


def test_tokenize_keeps_numbers():
    assert tokenize("Load 5.11 N at 10%") == ["load", "5.11", "n", "at", "10"]


def test_hybrid_search_ranks_the_matching_chunk_first():
    chunks = [Chunk("d:p1:c0", "d", 1, "thermal resistance of cardigan fabrics"),
              Chunk("d:p2:c0", "d", 2, TABLE),
              Chunk("d:p3:c0", "d", 3, "air permeability of rib structures")]
    idx = Index.build(chunks, HashEmbedder())
    hits, mode = idx.search("maximum load at 10% strain", k=2)
    assert mode == "hybrid" and hits[0].chunk.id == "d:p2:c0"


def test_search_falls_back_to_bm25_without_embeddings():
    idx = Index([Chunk("d:p1:c0", "d", 1, TABLE)])
    hits, mode = idx.search("load strain")
    assert mode == "bm25" and hits


# --- citations.resolve ------------------------------------------------------------------

ROW = {"fabric_id": "f", "name": "tension_wale@0.10", "doc_id": "d", "chunk_id": "d:p2:c0",
       "quote": "R1 5.11±0.2", "quoted_number": "5.11", "decimal_comma": "", "factor": "1",
       "derivation": "same unit"}


def _resolve(row, value=5.11):
    return resolve([row], {("f", "tension_wale@0.10"): value}, {"d:p2:c0": Chunk("d:p2:c0", "d", 2, TABLE)},
                   {"d": {"title": "T"}})


def test_resolve_accepts_a_good_row():
    good, errs = _resolve(ROW)
    assert not errs and good[("f", "tension_wale@0.10")].page == 2


@pytest.mark.parametrize("patch", [{"doc_id": "other"}, {"chunk_id": "d:p9:c0"}, {"factor": "x"},
                                   {"quote": "made up"}, {"name": "shear"}])
def test_resolve_rejects_bad_rows(patch):
    good, errs = _resolve({**ROW, **patch})
    assert not good and len(errs) == 1


# --- the shipped citations all verify ---------------------------------------------------

def test_shipped_citations_all_verify():
    from pinnal.catalog import load_catalog, parameter_provenance
    from pinnal.rag.citations import load_verified

    values = {(f.id, r["name"]): r["value"] for f in load_catalog().values() for r in parameter_provenance(f)}
    good, errs = load_verified(values)
    assert not errs, errs


def test_literature_rows_have_a_verified_citation():
    """Status 'literature' is a claim that a document states the value; hold it to that."""
    from pinnal.catalog import load_catalog, parameter_provenance
    from pinnal.rag.citations import load_verified

    rows = {(f.id, r["name"]): r for f in load_catalog().values() for r in parameter_provenance(f)}
    good, _ = load_verified({k: r["value"] for k, r in rows.items()})
    missing = [k for k, r in rows.items() if r["status"] == "literature" and k not in good]
    assert not missing, missing

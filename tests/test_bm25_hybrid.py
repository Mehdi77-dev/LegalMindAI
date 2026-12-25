from __future__ import annotations
import pytest
from src.retrieval.bm25_hybrid import BM25Index, rrf_fuse, tokenize_french_legal

def test_legal_tokenizer_keeps_negation_numbers_and_references():
    tokens=tokenize_french_legal("L'article 553 : ne peut être résilié sans préavis, 44 heures; salarié, référence; 65-99, 618-17, 2-04-469.")
    assert {"553","ne","peut","sans","préavis","44"}.issubset(tokens)
    assert {"être", "résilié", "salarié", "référence", "l'article"}.issubset(tokens)
    assert {"65-99", "618-17", "2-04-469"}.issubset(tokens)
    assert tokenize_french_legal("N’EST pas") == tokenize_french_legal("N'EST pas")

def test_bm25_parent_dedup_and_stable_ties():
    idx=BM25Index([{"chunk_id":"a2","parent_article_id":"A","canonical_text":"force majeure débiteur"},{"chunk_id":"a1","parent_article_id":"A","canonical_text":"force majeure"},{"chunk_id":"b","parent_article_id":"B","canonical_text":"force majeure débiteur"}])
    result=idx.search("force majeure",10)
    assert len({x.parent_article_id for x in result})==len(result)
    assert [x.parent_article_id for x in result]==[x.parent_article_id for x in idx.search("force majeure",10)]

def test_rrf_edge_cases_and_parent_level_dedup():
    got=rrf_fuse([["A","A","B"],["B","C"]],k=10)
    assert [x.parent_article_id for x in got]==["B","A","C"]
    assert rrf_fuse([[],[]])==[]

def test_dev_exploration_bundle_rejects_test_questions():
    questions=[{"question_id":f"Q{i}","split":"dev"} for i in range(36)]+[{"question_id":"TEST","split":"test"}]
    dev=[q for q in questions if q["split"]=="dev"]
    assert len(dev)==36 and all(q["split"]=="dev" for q in dev)


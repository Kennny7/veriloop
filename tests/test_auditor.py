"""Tests for Pillar 2: NLI claim extraction, contradiction detection, and strict grounding gate."""

from __future__ import annotations

from veriloop.pipelines.auditor import INSUFFICIENT_RECORDS_MESSAGE, extract_claims
from veriloop.schemas import RetrievedChunk


def test_extract_claims_splits_sentences() -> None:
    text = "John Hopfield won the 2024 Physics Prize. Demis Hassabis won for protein structure prediction."
    claims = extract_claims(text)
    assert len(claims) == 2


def test_extract_claims_preserves_middle_initials() -> None:
    text = "John M. Martinis shared the 2025 Physics Prize. Another winner also contributed."
    claims = extract_claims(text)
    assert len(claims) == 2
    assert claims[0].startswith("John M. Martinis")


def test_auditor_flags_category_contradiction(test_services) -> None:
    evidence = [
        RetrievedChunk(
            chunk_id="award_2024_physics_1037",
            source_id="nobel:2024_physics:1037",
            title="2024 Nobel Prize in Physics - John J. Hopfield",
            content="John Hopfield won the 2024 Nobel Prize in Physics for artificial neural networks.",
            rerank_score=0.95,
        )
    ]
    report = test_services.auditor.audit(
        draft_answer="John Hopfield won the 2024 Nobel Prize in Chemistry for protein folding.",
        evidence=evidence,
        query="John Hopfield 2024 Nobel Prize",
        strict_mode=True,
        use_llm_judge=False,
    )
    assert report.overall_status == "rejected"
    assert report.contradicted_count == 1
    assert report.final_answer == INSUFFICIENT_RECORDS_MESSAGE


def test_auditor_passes_entailed_claim(test_services) -> None:
    evidence = [
        RetrievedChunk(
            chunk_id="award_2024_chemistry_1040",
            source_id="nobel:2024_chemistry:1040",
            title="2024 Nobel Prize in Chemistry - Demis Hassabis",
            content="Demis Hassabis won the 2024 Nobel Prize in Chemistry for protein structure prediction.",
            rerank_score=0.95,
        )
    ]
    report = test_services.auditor.audit(
        draft_answer="Demis Hassabis won the 2024 Nobel Prize in Chemistry for protein structure prediction.",
        evidence=evidence,
        query="Demis Hassabis 2024 Chemistry",
        strict_mode=True,
        use_llm_judge=False,
    )
    assert report.overall_status == "grounded"
    assert report.entailed_count == 1
    assert report.grounding_score == 1.0


def test_auditor_empty_evidence_returns_insufficient_records(test_services) -> None:
    report = test_services.auditor.audit(
        draft_answer="Anyone won the Computer Science Nobel Prize.",
        evidence=[],
        strict_mode=True,
        use_llm_judge=False,
    )
    assert report.overall_status == "insufficient_records"
    assert report.grounding_score == 0.0
    assert report.final_answer == INSUFFICIENT_RECORDS_MESSAGE

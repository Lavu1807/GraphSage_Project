import pytest

from evaluation.confidence_engine import ConfidenceEngine
from utils.helpers import Citation, VerificationReport


@pytest.fixture
def engine():
    return ConfidenceEngine()


def test_retrieval_confidence_no_history(engine):
    assert engine.calculate_retrieval_confidence(None) == 0.0


def test_grounding_confidence_perfect(engine):
    report = VerificationReport(
        verification_status="PASSED",
        grounding_score=1.0,
        unsupported_claims=[],
        missing_citations=[],
        verification_summary="",
    )
    assert engine.calculate_grounding_confidence(report) == 100.0


def test_grounding_confidence_with_hallucination(engine):
    report = VerificationReport(
        verification_status="FAILED",
        grounding_score=0.7,
        unsupported_claims=["Fake claim 1", "Fake claim 2"],
        missing_citations=[],
        verification_summary="",
    )
    # Base = 70.0, penalty = 2 * 15 = 30. Result = 40.0
    assert engine.calculate_grounding_confidence(report) == 40.0


def test_citation_confidence(engine):
    citations = [Citation("text1", "doc1", 0.9), Citation("text2", "doc2", 0.8)]
    assert engine.calculate_citation_confidence("Answer", citations) == 85.0

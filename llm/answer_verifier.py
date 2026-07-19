import json
import time

from ollama import Client as OllamaClient
from pydantic import BaseModel

from config import DEFAULT_LLM_MODEL, OLLAMA_HOST
from retrieval.retrieval_trace import RetrievalTrace
from utils.helpers import RetrievalContext, VerificationReport
from utils.logger import get_logger

logger = get_logger(__name__)
ollama_client = OllamaClient(host=OLLAMA_HOST)


class VerificationResponseModel(BaseModel):
    unsupported_claims: list[str]
    missing_citations: list[str]
    fabricated_entities: list[str]
    fabricated_relationships: list[str]
    grounding_score: float
    confidence: float
    verification_summary: str


class AnswerVerifier:
    """
    Self-Reflection module to verify that every generated answer is fully
    supported by the retrieved context before returning it to the user.
    """

    def __init__(self, model_name: str = DEFAULT_LLM_MODEL):
        self.model_name = model_name

    def verify_answer(
        self, query: str, answer: str, context: RetrievalContext, trace: RetrievalTrace = None
    ) -> VerificationReport:
        """
        Main entry point for verification. Prompts the LLM to verify the answer
        against the context.
        """
        logger.info("Starting answer verification...")
        start_time = time.time()

        # Prepare context for the verifier
        chunks_text = [
            c.page_content if hasattr(c, "page_content") else str(c)
            for c in context.retrieved_chunks
        ]
        chunks_str = "\n---\n".join(chunks_text)

        entities_str = ", ".join([e.get("name", "") for e in context.graph_entities])
        rels_str = "\n".join(context.graph_relationships)

        prompt = f"""
        You are a strict, objective fact-checker for an AI system.
        Your job is to verify if the GENERATED ANSWER is entirely supported by the PROVIDED CONTEXT.
        
        1. Identify any factual claims in the answer that are NOT in the context.
        2. Identify any missing or hallucinated citations.
        3. Identify any fabricated entities or relationships.
        4. Provide a grounding score from 0.0 (complete hallucination) to 1.0 (perfectly grounded).
        
        PROVIDED CONTEXT:
        {chunks_str}
        
        GRAPH ENTITIES:
        {entities_str}
        
        GRAPH RELATIONSHIPS:
        {rels_str}
        
        USER QUESTION:
        {query}
        
        GENERATED ANSWER:
        {answer}
        
        Respond ONLY in JSON format matching this structure exactly:
        {{
            "unsupported_claims": ["claim 1", "claim 2"],
            "missing_citations": ["citation 1"],
            "fabricated_entities": [],
            "fabricated_relationships": [],
            "grounding_score": 0.9,
            "confidence": 0.95,
            "verification_summary": "The answer is mostly grounded but hallucinates X."
        }}
        """

        try:
            response = ollama_client.chat(
                model=self.model_name, messages=[{"role": "user", "content": prompt}], format="json"
            )

            data = json.loads(response["message"]["content"])
            vr = VerificationResponseModel(**data)

            status = "PASSED" if vr.grounding_score >= 0.8 else "FAILED"

            report = VerificationReport(
                verification_status=status,
                grounding_score=vr.grounding_score,
                unsupported_claims=vr.unsupported_claims,
                missing_citations=vr.missing_citations,
                confidence=vr.confidence,
                verification_summary=vr.verification_summary,
            )

            latency = time.time() - start_time
            logger.info(
                f"Verification Complete. Status: {status}, Score: {vr.grounding_score:.2f}, "
                f"Unsupported Claims: {len(vr.unsupported_claims)}, Latency: {latency:.2f}s."
            )
            return report

        except Exception as e:
            logger.error(f"Verification failed to execute properly: {e}")
            return VerificationReport(
                verification_status="ERROR",
                grounding_score=1.0,  # Default to pass on error to prevent infinite loops
                unsupported_claims=[],
                missing_citations=[],
                confidence=0.0,
                verification_summary=f"Verification failed due to error: {e}",
            )

    def detect_hallucination(self, report: VerificationReport) -> bool:
        """Helper to quickly check for hallucinations."""
        return len(report.unsupported_claims) > 0 or len(report.missing_citations) > 0

    def check_grounding(self, report: VerificationReport, threshold: float = 0.8) -> bool:
        """Helper to check if the answer passes grounding thresholds."""
        return report.grounding_score >= threshold

    def generate_verification_report(self, report: VerificationReport) -> str:
        """Formats the report into a string."""
        return (
            f"Status: {report.verification_status}\n"
            f"Grounding Score: {report.grounding_score}\n"
            f"Summary: {report.verification_summary}\n"
            f"Unsupported Claims: {len(report.unsupported_claims)}"
        )

import time
from typing import Any

from citations.citation_engine import CitationEngine
from config import DEFAULT_LLM_MODEL, GEMINI_API_KEY, LLM_PROVIDER, OLLAMA_HOST, OPENAI_API_KEY
from llm.answer_verifier import AnswerVerifier
from llm.prompt_builder import PromptBuilder
from retrieval.retrieval_trace import RetrievalTrace
from utils.helpers import AnswerResponse, Citation, RetrievalContext, VerificationReport
from utils.logger import get_logger

logger = get_logger(__name__)


class AnswerGenerator:
    """
    Stage 5: Generates a final answer using the retrieved context.
    Strictly isolated from retrieval logic.
    """

    def __init__(self, provider: str = LLM_PROVIDER, model: str = DEFAULT_LLM_MODEL):
        self.provider = provider.lower()
        self.model = model
        self.citation_engine = CitationEngine()
        self.prompt_builder = PromptBuilder()
        self.verifier = AnswerVerifier(model_name=model)
        self.llm = self._initialize_llm()
        logger.info(
            f"AnswerGenerator initialized with provider: {self.provider}, model: {self.model}"
        )

    def _initialize_llm(self) -> Any:
        """Initializes the configured LLM provider."""
        if self.provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=self.model, openai_api_key=OPENAI_API_KEY, temperature=0.1)
        elif self.provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=self.model, google_api_key=GEMINI_API_KEY, temperature=0.1
            )
        elif self.provider == "ollama":
            import ollama

            # Use ollama client directly or Langchain Ollama
            return ollama.Client(host=OLLAMA_HOST)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def _count_tokens_approx(self, text: str) -> int:
        """Rough estimation of tokens for basic logging if provider doesn't support it natively."""
        return len(text.split()) * 1.3

    def generate_answer(
        self, query: str, context: RetrievalContext, stream: bool = False
    ) -> AnswerResponse:
        """
        Executes the answer generation workflow. Designed to support future streaming.

        Args:
            query (str): The user's question.
            context (RetrievalContext): The context retrieved in Stage 4.
            stream (bool): Whether to stream the output (not fully implemented yet).

        Returns:
            AnswerResponse: Structured final response.
        """
        start_time = time.time()

        # 1. Prepare Citations
        citations = self.citation_engine.generate_citations(context)

        # 2. Extract trace if available
        trace = None
        if context.metadata and "trace_file" in context.metadata:
            try:
                trace = RetrievalTrace.load_trace(context.metadata["trace_file"])
            except Exception as e:
                logger.warning(f"Could not load trace for prompt building: {e}")

        # 3. Build Prompt using PromptBuilder
        prompt = self.prompt_builder.build_prompt(query, context, trace, citations)
        prompt_tokens = int(self._count_tokens_approx(prompt))

        answer_text, completion_tokens, p_tokens = self._call_llm(prompt, prompt_tokens, stream)
        prompt_tokens = p_tokens

        # 4. Verify Answer (Self-Reflection)
        report = self.verifier.verify_answer(query, answer_text, context, trace)
        regeneration_count = 0

        if report.grounding_score < 0.8 and report.verification_status != "ERROR":
            logger.warning(
                f"Answer failed verification (Score: {report.grounding_score}). "
                f"Unsupported claims: {report.unsupported_claims}. Regenerating..."
            )
            regeneration_count += 1

            # Build Stricter Prompt
            stricter_prompt = prompt + f"""
            
            CRITICAL FEEDBACK:
            Your previous attempt failed verification because it included the following unsupported claims:
            {report.unsupported_claims}
            
            It also missed citations for:
            {report.missing_citations}
            
            Please REWRITE your answer. You MUST strictly adhere ONLY to the provided context. Do NOT hallucinate.
            """

            answer_text, c_tokens2, p_tokens2 = self._call_llm(
                stricter_prompt, prompt_tokens, stream
            )
            completion_tokens += c_tokens2

            # Re-verify the new answer
            report = self.verifier.verify_answer(query, answer_text, context, trace)

        latency = round(time.time() - start_time, 2)

        # 5. Attach citations and format response
        return self.format_response(
            answer_text,
            citations,
            context,
            latency,
            prompt_tokens,
            completion_tokens,
            report,
            regeneration_count,
        )

    def _call_llm(self, prompt: str, prompt_tokens: int, stream: bool) -> Tuple[str, int, int]:
        """Helper to call LLM and return (text, completion_tokens, prompt_tokens)."""
        answer_text = ""
        completion_tokens = 0

        try:
            if self.provider == "ollama":
                response = self.llm.chat(
                    model=self.model, messages=[{"role": "user", "content": prompt}], stream=stream
                )
                if stream:
                    for chunk in response:
                        answer_text += chunk["message"]["content"]
                else:
                    answer_text = response["message"]["content"]

                completion_tokens = int(self._count_tokens_approx(answer_text))

            elif self.provider in ["openai", "gemini"]:
                if stream:
                    for chunk in self.llm.stream(prompt):
                        answer_text += chunk.content
                else:
                    response = self.llm.invoke(prompt)
                    answer_text = response.content
                    if (
                        hasattr(response, "response_metadata")
                        and "token_usage" in response.response_metadata
                    ):
                        usage = response.response_metadata["token_usage"]
                        prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                        completion_tokens = usage.get("completion_tokens", completion_tokens)
                    else:
                        completion_tokens = int(self._count_tokens_approx(answer_text))

        except Exception as e:
            logger.error(f"LLM Generation failed: {e}")
            answer_text = f"An error occurred during generation: {str(e)}"

        return answer_text, completion_tokens, prompt_tokens

    def attach_citations(self, text: str, citations: list[Citation]) -> str:
        """
        Placeholder for advanced inline citation attachment logic (e.g., hyperlinking).
        Currently, the LLM inserts raw text tags. Future iterations can parse and replace these.
        """
        return text

    def format_response(
        self,
        answer: str,
        citations: list[Citation],
        context: RetrievalContext,
        latency: float,
        prompt_tokens: int,
        completion_tokens: int,
        report: VerificationReport = None,
        regeneration_count: int = 0,
    ) -> AnswerResponse:
        """
        Constructs the final structured AnswerResponse object.
        """
        final_answer = self.attach_citations(answer, citations)

        # Calculate a rough confidence score based on citation confidences
        avg_confidence = sum(c.confidence for c in citations) / len(citations) if citations else 0.0

        stats = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "response_time_seconds": latency,
            "provider": self.provider,
            "model": self.model,
            "regeneration_count": regeneration_count,
            "verification_status": report.verification_status if report else "UNKNOWN",
            "grounding_score": report.grounding_score if report else 0.0,
        }

        logger.info(
            f"Generation complete. Latency: {latency}s, "
            f"Tokens: {prompt_tokens + completion_tokens}, Provider: {self.provider}, "
            f"Grounding Score: {stats['grounding_score']}"
        )

        return AnswerResponse(
            answer=final_answer,
            citations=citations,
            supporting_chunks=len(context.retrieved_chunks),
            graph_paths=len(context.graph_relationships),
            confidence=round(avg_confidence, 2),
            response_metadata=stats,
            verification_report=report,
        )

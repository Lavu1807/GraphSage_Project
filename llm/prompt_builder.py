import os
from collections import defaultdict

from retrieval.retrieval_trace import RetrievalTrace
from utils.helpers import Citation, RetrievalContext
from utils.logger import get_logger

logger = get_logger(__name__)

PROMPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts")
MAX_CONTEXT_TOKENS = int(os.environ.get("MAX_CONTEXT_TOKENS", 4000))


class PromptBuilder:
    """
    Intelligently organizes retrieved information before passing it to the LLM.
    Improves answer quality while reducing unnecessary context.
    """

    def __init__(self, max_tokens: int = MAX_CONTEXT_TOKENS):
        self.max_tokens = max_tokens
        self.system_prompt_template = self._load_template("system_prompt.txt")
        self.answer_prompt_template = self._load_template("answer_prompt.txt")
        self.citation_prompt_template = self._load_template("citation_prompt.txt")

    def _load_template(self, filename: str) -> str:
        """Loads a prompt template from disk."""
        filepath = os.path.join(PROMPTS_DIR, filename)
        try:
            with open(filepath, encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            logger.error(f"Failed to load prompt template {filename}: {e}")
            return ""

    def _estimate_tokens(self, text: str) -> int:
        """Rough estimation of token count."""
        return int(len(text.split()) * 1.3)

    def optimize_context(self, citations: list[Citation]) -> tuple[list[Citation], int]:
        """
        Removes duplicate information and keeps only the highest-ranked chunks.
        Returns the optimized citations and the number of chunks removed.
        """
        unique_texts = {}
        removed_count = 0

        for cit in citations:
            text = cit.source_text.strip()
            # Basic deduplication by exact text match
            if text in unique_texts:
                removed_count += 1
                # If the new one has a higher confidence/score, we could replace it.
                # Assuming citations are pre-sorted by rank, we keep the first one.
                continue
            unique_texts[text] = cit

        return list(unique_texts.values()), removed_count

    def rank_context(
        self, citations: list[Citation], trace: RetrievalTrace = None
    ) -> list[Citation]:
        """
        Prioritizes chunks using rerank score, graph relevance, and retrieval confidence.
        Assumes citations have confidence metrics attached from the CitationEngine.
        """
        # Sort primarily by confidence/score
        return sorted(citations, key=lambda c: c.confidence, reverse=True)

    def compress_context(
        self, citations: list[Citation], max_tokens_for_chunks: int
    ) -> tuple[dict[str, list[Citation]], int]:
        """
        Groups chunks by document and truncates the lowest-ranked chunks if necessary.
        """
        grouped_citations = defaultdict(list)
        current_tokens = 0
        accepted_citations = []
        truncated_count = 0

        for cit in citations:
            tokens = self._estimate_tokens(cit.source_text)
            if current_tokens + tokens > max_tokens_for_chunks:
                truncated_count += 1
                continue

            grouped_citations[cit.source_document].append(cit)
            accepted_citations.append(cit)
            current_tokens += tokens

        return grouped_citations, truncated_count

    def generate_system_prompt(self) -> str:
        """Returns the system prompt."""
        return self.system_prompt_template

    def build_prompt(
        self,
        query: str,
        context: RetrievalContext,
        trace: RetrievalTrace,
        citations: list[Citation],
    ) -> str:
        """
        Builds the final optimized prompt string.
        """
        initial_chunk_count = len(citations)

        # 1. Optimize Context (Deduplicate)
        optimized_citations, duplicate_removed = self.optimize_context(citations)

        # 2. Rank Context
        ranked_citations = self.rank_context(optimized_citations, trace)

        # Calculate tokens available for chunks
        base_prompt_tokens = (
            self._estimate_tokens(self.system_prompt_template)
            + self._estimate_tokens(self.answer_prompt_template)
            + self._estimate_tokens(self.citation_prompt_template)
            + self._estimate_tokens(query)
        )

        graph_entities_str = ", ".join([e.get("name", "") for e in context.graph_entities])
        graph_rels_str = "\n".join(context.graph_relationships)

        graph_tokens = self._estimate_tokens(graph_entities_str) + self._estimate_tokens(
            graph_rels_str
        )

        available_tokens = max(0, self.max_tokens - (base_prompt_tokens + graph_tokens))

        # 3. Compress Context (Group & Truncate)
        grouped_chunks, truncated_count = self.compress_context(ranked_citations, available_tokens)

        # 4. Format Chunks
        chunks_text_blocks = []
        for doc_name, docs in grouped_chunks.items():
            chunks_text_blocks.append(f"Document: {doc_name}")
            for cit in docs:
                source_tag = f"[{cit.source_document} | Chunk {cit.chunk_number}]"
                chunks_text_blocks.append(f"{source_tag}:\n{cit.source_text}")
            chunks_text_blocks.append("")  # Empty line separator

        formatted_chunks = "\n".join(chunks_text_blocks)

        # 5. Build Final String
        final_prompt = self.answer_prompt_template.format(
            system_instructions=self.system_prompt_template,
            semantic_chunks=formatted_chunks,
            graph_entities=graph_entities_str,
            graph_relationships=graph_rels_str,
            citation_instructions=self.citation_prompt_template,
            user_query=query,
        )

        final_tokens = self._estimate_tokens(final_prompt)
        total_removed = duplicate_removed + truncated_count
        compression_ratio = total_removed / initial_chunk_count if initial_chunk_count > 0 else 0.0

        logger.info(
            f"Prompt Builder Stats: Initial Chunks: {initial_chunk_count}, "
            f"Removed: {total_removed} (Dups: {duplicate_removed}, Truncated: {truncated_count}), "
            f"Final Tokens: ~{final_tokens}, Compression Ratio: {compression_ratio:.2f}"
        )

        return final_prompt

# Evaluation Framework

GraphSage includes a sophisticated evaluation framework inside the `evaluation/` module to objectively measure the quality of the RAG pipeline.

## Evaluation Dataset Format
The system consumes a JSON-based ground truth dataset defined in `EVALUATION__EVAL_DATASET_PATH`. The schema expects a list of query objects:
```json
[
  {
    "query": "What database does GraphSage use for graphs?",
    "expected_answer": "Neo4j",
    "relevant_chunks": ["DOC001_CH002"]
  }
]
```

## Retrieval Metrics
The framework automatically calculates mathematical IR metrics:
- **Precision@K**: The percentage of retrieved chunks that are actually relevant.
- **Recall@K**: The percentage of all relevant chunks that were successfully retrieved.
- **MRR (Mean Reciprocal Rank)**: Evaluates how high the *first* relevant chunk was ranked by the Cross-Encoder.
- **NDCG (Normalized Discounted Cumulative Gain)**: Evaluates the overall ranking quality, penalizing relevant chunks that appear too far down the list.

## Generation Metrics
- **Citation Coverage**: The ratio of factual claims in the answer backed by explicit chunk citations.
- **Grounding Score**: The mathematical score assigned by the `AnswerVerifier` evaluating how deeply the answer roots into the context.
- **Hallucination Rate**: The frequency at which the `AnswerVerifier` is forced to trigger an auto-regenerate loop.

## Benchmark Execution
Benchmarks are executed via the `BenchmarkRunner`. It iterates the dataset through competing configurations (e.g., "Vector Only" vs "Hybrid Vector+Graph") to objectively quantify whether graph paths are improving Recall.

## Report Generation
Execution generates raw data saved to `evaluation/reports/`. The results are visualized using `matplotlib` bar charts exported to `evaluation/plots/` for easy pipeline comparisons.

## Limitations of Evaluation
- **Heuristic Grounding**: Evaluating the Grounding Score often requires an LLM-as-a-Judge, which itself can be flawed.
- **Ground Truth Drift**: As the underlying chunk IDs change (e.g., due to tweaking the chunking parameters), the hardcoded `relevant_chunks` in the dataset may break, requiring the dataset to be manually updated.

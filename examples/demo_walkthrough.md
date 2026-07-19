# GraphSage Demo Walkthrough

This document guides you through a complete, end-to-end usage flow of the GraphSage application.

## 1. Upload Document
Launch the application via `streamlit run app.py`. On the left sidebar, use the file uploader to select a sample PDF (e.g., a technical architecture document). The system accepts `.pdf`, `.docx`, `.txt`, and `.md`.

## 2. Process Document
Click the **"Process Documents"** button. The system will now execute the ingestion pipeline:
- The PDF is parsed into text.
- The text is chunked into 1000-character overlapping segments.
- Sentence Transformers generate dense embeddings for ChromaDB.
- Simultaneously, the local LLM parses the chunks to extract entities (e.g., "PostgreSQL") and relationships (e.g., "DEPENDS_ON").

## 3. Build Index & Graph
This step occurs automatically during Step 2. You will see a success message indicating how many vectors were added to ChromaDB and how many nodes/edges were added to Neo4j.

## 4. Ask Question
In the main chat input, type:
> *"Trace the relationship between the core software platform and its database."*

## 5. Inspect Citations
The LLM will generate a response. Notice the bracketed numbers (e.g., `[1]`) inline with the text. Hover over or click these citations to reveal the exact Document name, Chunk ID, and Page Number where the claim originated.

## 6. Inspect Retrieval Trace
Below the answer, expand the **"Retrieval Trace"** accordion. Here you can see:
- How the Query Expander rewrote your prompt.
- Which specific chunks ChromaDB returned.
- Which distinct graph nodes Neo4j traversed.
- How the Cross-Encoder aggressively down-scored irrelevant chunks.

## 7. Review Confidence
Expand the **"Confidence Report"** accordion. You will see the heuristic 0-100 score, composed of Retrieval Density, Grounding Score, and Citation Coverage, validating the safety of the generated answer.

## 8. Submit Feedback
Click the 👍 or 👎 buttons below the answer. This securely logs your query, the retrieved context, and your satisfaction metric into the local `data/feedback/` storage for future evaluation.

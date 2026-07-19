# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability within GraphSage, please open a GitHub issue. Do not discuss sensitive vulnerabilities in public forums.

## Protecting API Keys & Credentials
- **API Keys**: Never commit API keys (e.g. OpenAI or Gemini) to version control. Always use the `.env` file, which is protected by `.gitignore`.
- **Neo4j Credentials**: Neo4j credentials should be stored securely and passed exclusively via environment variables (`NEO4J__PASSWORD`).

## Uploaded-Document Privacy & Local Data Retention
GraphSage is designed to run locally. Unless you explicitly configure a hosted LLM provider in your `.env` file, all document processing, embedding, and text generation occurs entirely on your local machine.
- Local data is retained in `data/`. If you handle sensitive corporate data, ensure the local storage drive is fully encrypted.

## Unsafe Deserialization & FAISS Index Trust
GraphSage supports FAISS as a secondary vector store. Loading untrusted `.faiss` or `.pkl` indexes can lead to arbitrary code execution. Only load FAISS indexes that you generated locally.

## Path Traversal Prevention
The document loader explicitly sanitizes incoming file paths. Do not attempt to bypass this sanitization when adding custom document extensions.

## Malicious Source Documents & Prompt Injection
RAG systems are susceptible to prompt injection if malicious instructions are embedded in the source documents. Because GraphSage processes documents locally, this is primarily a risk if you expose the application UI to public internet users. Currently, there are no built-in prompt injection filters. Ensure you trust the documents you ingest.

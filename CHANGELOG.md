# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

### Added
- **Core Abstractions**: A complete `plugins/` abstraction layer for LLMs, graph providers, and retrievers.
- **Resiliency**: Centralized `core/exceptions.py` and graceful degradation via `@safe_execution`.
- **Self-Documenting Infrastructure**: AST-based documentation generator in `scripts/generate_docs.py`.
- **Code Quality Suite**: Pre-commit hooks including `black`, `ruff`, `isort`, `mypy`, and `bandit`.
- **Testing & Benchmarking**: Pytest infrastructure and an objective performance analytics engine in `evaluation/`.
- **Feedback Loop**: Local storage schema `feedback/` to track and analyze user satisfaction.
- **Adaptive Retrieval**: Self-healing retry loops that dynamically expand graph hops or vector `top_k`.
- **Explainability**: Complete `RetrievalTrace` logging providing transparent insight into hybrid fusion rankings.
- **Incremental Indexing**: Hash-based document versioning to surgically update ChromaDB and Neo4j.
- **Answer Verification**: Auto-regeneration pipelines ensuring citations actually support generated statements.
- **Knowledge Graph Integration**: Extraction of structured entities and typed relationships stored natively in Neo4j.
- **Metadata Management**: Robust chunk tracking preserving file context throughout the vector lifecycle.

### Changed
- Refactored `config.py` into a centralized `config/` Pydantic settings module.

### Fixed
- Addressed memory leaks in cross-encoder ranking.

### Security
- Added `bandit` to pre-commit to statically scan for hardcoded credentials.

# Repository Manual Review List

This file tracks the results of Phase 1 and Phase 7 (Repository Inspection & Cleanup).

## Repository Strengths
- Highly decoupled plugin architecture (`plugins/`).
- Robust exception handling and fallback mechanism (`core/recovery.py`).
- Clear separation between vector storage (ChromaDB/FAISS) and structural memory (Neo4j).
- Built-in verification loop for hallucination prevention (`llm/answer_verifier.py`).
- Objective automated benchmarking suite (`evaluation/`).

## Missing GitHub Essentials
- Handled in Phase 3. Essential community and security documents were successfully deployed.

## Files Requiring Cleanup / Potentially Obsolete
- **`config.py`**: This file was refactored in an earlier phase into the `config/` module. However, because we maintained backward compatibility, it might be heavily aliased. **Recommendation: Manual Review** to ensure it isn't completely dead code.
- **`config_old.py`**: A leftover backup file. **Recommendation: Delete** after confirming `config/settings.py` works perfectly.
- **`app.py`**: Ensure all references in the UI correctly point to the new `plugins/` abstraction instead of hardcoded modules.

## Security Concerns
- **`.env` tracked files**: The `validate_repository.py` script ensures `.env` is ignored, but historically `.env` may exist in the git cache. **Recommendation: Manual Review** (`git rm --cached .env`).
- **FAISS Deserialization**: `data/faiss/*.pkl` or `.faiss` index files can pose arbitrary code execution risks if shared. **Recommendation**: Never commit the `data/` folder (enforced in `.gitignore`).

## Recommended Safe Fixes
- Add a `docs/screenshots/` folder so users know exactly where to place visual assets.
- Separate `pytest`, `ruff`, and `black` out of the main `requirements.txt` into `requirements-dev.txt`.

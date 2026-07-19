# Contributing to GraphSage

## Development Setup
1. Fork and clone the repository.
2. Ensure you have Python 3.11+.
3. Create and activate a virtual environment.
4. Install dependencies: `pip install -r requirements.txt` and `pip install -r requirements-dev.txt`.
5. Install pre-commit hooks: `pre-commit install`.

## Coding Conventions
- We strictly enforce formatting using `black` and `isort`.
- Linting is handled by `ruff`.
- Strict typing is enforced by `mypy`.
- You can run the static analysis suite via `pre-commit run --all-files`.

## Branch and Commit Naming
- **Branches**: Prefix branches with `feature/`, `bugfix/`, or `docs/`.
- **Commits**: Use imperative mood (e.g., "Add document loader", not "Added document loader").

## Running Tests
Tests are executed using `pytest`. Ensure all databases are mocked.
```bash
pytest tests/
```

## Running Static Analysis
```bash
ruff check .
mypy .
bandit -r .
```

## Extending GraphSage Plugins
GraphSage relies on `plugins/manager.py` for architecture abstractions.

- **Adding document loaders**: Implement the custom LangChain loader in `ingestion/loader.py`.
- **Adding retrieval strategies**: Inherit from `Retriever` in `plugins/interfaces.py` and register it using `PluginManager.register_plugin("retriever", "your_strategy", YourClass)`.
- **Adding embedding providers**: Inherit from `EmbeddingProvider`.
- **Adding graph components**: Inherit from `GraphProvider`.

## Pull Request Checklist
- [ ] Tests added/updated and passing locally.
- [ ] Code passes all pre-commit hooks (Black, Ruff, mypy).
- [ ] Added type hints to all new methods.
- [ ] Documentation updated if API changes were made.

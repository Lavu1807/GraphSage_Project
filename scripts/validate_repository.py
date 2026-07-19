"""
Repository Validation Script for GraphSage.

Usage:
    python scripts/validate_repository.py

This script performs a comprehensive pre-flight check of the repository to ensure
all required GitHub presentation materials, security guardrails, and structural
components are in place before public release.
"""

import os
import re
import sys
import py_compile
from typing import List

# === CONFIGURATION ===

REQUIRED_FILES = [
    "README.md",
    ".gitignore",
    ".env.example",
    "LICENSE",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "requirements.txt",
    "requirements-dev.txt",
    "app.py"
]

REQUIRED_DIRS = [
    "core", "config", "docs", "evaluation", "examples", "feedback",
    "ingestion", "llm", "plugins", "retrieval", "scripts", "tests", "utils"
]

UNSUPPORTED_CLAIMS = [
    "kubernetes", "docker", "aws", "gcp", "azure",
    "ci/cd", "vercel", "railway", "render"
]

SUSPICIOUS_PATTERNS = [
    r"(?i)api[_-]?key\s*=\s*['\"][a-zA-Z0-9_-]{20,}['\"]",
    r"sk-[a-zA-Z0-9]{40,}",
    r"[a-zA-Z]:\\[a-zA-Z0-9_\\\s]+"  # Hardcoded Windows paths like C:\Users\...
]

# === VALIDATORS ===

def check_paths() -> List[str]:
    """Ensures all required files and directories exist."""
    errors = []
    for d in REQUIRED_DIRS:
        if not os.path.isdir(d):
            errors.append(f"[ERROR] Missing required directory: {d}")
    for f in REQUIRED_FILES:
        if not os.path.isfile(f):
            errors.append(f"[ERROR] Missing required file: {f}")
    return errors

def check_python_compilation() -> List[str]:
    """Ensures all Python files compile successfully."""
    errors = []
    for root, _, files in os.walk("."):
        if "venv" in root or "__pycache__" in root or ".git" in root:
            continue
        for file in files:
            if file.endswith(".py"):
                path = os.path.join(root, file)
                try:
                    py_compile.compile(path, doraise=True)
                except Exception as e:
                    errors.append(f"[ERROR] Syntax error in {path}: {str(e)}")
    return errors

def check_secrets_and_paths() -> List[str]:
    """Scans for hardcoded secrets and local Windows paths."""
    errors = []
    for root, _, files in os.walk("."):
        if any(ignore in root for ignore in ["venv", ".git", "data", "scripts"]):
            continue
        for file in files:
            if file.endswith((".py", ".md", ".json", ".txt", ".example")):
                path = os.path.join(root, file)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        content = f.read()
                        for pattern in SUSPICIOUS_PATTERNS:
                            if re.search(pattern, content):
                                errors.append(f"[WARNING] Potential secret/hardcoded path in {path}")
                except Exception:
                    pass
    return errors

def check_readme_claims() -> List[str]:
    """Ensures the README does not make unsupported deployment claims."""
    errors = []
    if os.path.isfile("README.md"):
        with open("README.md", "r", encoding="utf-8") as f:
            content = f.read().lower()
            for claim in UNSUPPORTED_CLAIMS:
                if claim in content:
                    errors.append(f"[ERROR] Unsupported claim found in README.md: '{claim}'")
    return errors

def check_illustrative_samples() -> List[str]:
    """Ensures sample files are explicitly marked as illustrative."""
    errors = []
    sample_json = os.path.join("examples", "sample_output.json")
    if os.path.isfile(sample_json):
        with open(sample_json, "r", encoding="utf-8") as f:
            if "illustrative" not in f.read().lower():
                errors.append(f"[ERROR] {sample_json} is missing the 'illustrative' disclaimer.")
    return errors

def run_validation():
    """Executes all validators and prints the summary."""
    print("========================================")
    print("Starting GraphSage Repository Validation")
    print("========================================\n")
    
    all_errors = []
    all_errors.extend(check_paths())
    all_errors.extend(check_python_compilation())
    all_errors.extend(check_secrets_and_paths())
    all_errors.extend(check_readme_claims())
    all_errors.extend(check_illustrative_samples())
    
    if not all_errors:
        print("[SUCCESS] All repository validations passed perfectly.")
        print("The repository is ready for public GitHub release.")
        sys.exit(0)
    else:
        print("[FAILED] The following issues were found:")
        for error in all_errors:
            print(error)
        sys.exit(1)

if __name__ == "__main__":
    run_validation()

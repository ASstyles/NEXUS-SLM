# Contributing to NEXUS-SLM

Thank you for contributing to NEXUS-SLM. All contributors are expected to follow strict data integrity, reproducibility, and safety verification standards.

## Development Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Install CPU PyTorch from PyTorch's scoped CPU index, then core + dev tools:
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0,<2.16.0"
pip install -e ".[dev]"
pip check
```

## Canonical Commands

Before opening a pull request, run the canonical evaluation, audit, report generation, and test suite:

```bash
python -m nexus audit-data
python -m nexus evaluate --dataset synthetic-test --engine heuristic
python -m nexus evaluate --dataset v3-test --engine heuristic
python -m nexus generate-reports
python -m nexus validate-results
ruff check src api nexus tests
mypy nexus src/utils/hashing.py src/inference/policy.py src/inference/rules.py
pytest -v
```

## Pull Request Rules

1. **Never manually edit synchronized benchmark tables** inside `README.md`, `docs/RESULTS.md`, `docs/dataset_card.md`, or `docs/model_card.md` between `<!-- SYNC:* -->` markers; regenerate them using `python -m nexus generate-reports`.
2. **Preserve historical benchmarks** inside `experiments/results/archive_v1/` and `data/v2_clean_template_grouped/`.
3. **Never add raw binary model weights** or duplicate tokenizer copies (`tokenizer.json`) into git history; register remote artifacts with exact SHA-256 checksums in `models/artifact_manifest.json`.
4. **Never compromise safety invariants:** all critical-priority and verified safety threats must retain `critical_false_negatives == 0`.
5. **Cross-platform hygiene:** commit all text files with LF line endings (`.gitattributes`), hash JSON/JSONL using `src.utils.hashing.compute_all_hashes`, and never include local filesystem URLs (`file:///...` or machine user paths) in docs or artifacts.

# Contributing to HumanSense AI

Thank you for considering a contribution. This project aims to stay a
**professional, honest, privacy-respecting** video analytics platform — the
guidelines below keep it that way.

## Development setup

```bash
git clone <your-fork-url> && cd humansense-ai
python3.10 -m venv .venv && source .venv/bin/activate   # Windows: py -3.10 -m venv .venv; .\.venv\Scripts\Activate.ps1  (Python 3.10.x required)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pip install -e .
make weights        # download YOLO weights (~12 MB)
pytest tests/unit   # sanity check
```

## Ground rules

1. **Conventional Commits** — `feat:`, `fix:`, `test:`, `docs:`, `refactor:`,
   `perf:`, `ci:`, `build:`.
2. **Honesty about model behavior.** Never fabricate metrics, benchmarks, or
   "trained" claims. Evaluation results must be reproducible from committed
   code plus documented data. Distinguish clearly between:
   * learned model predictions (`source: lstm`),
   * heuristic outputs (`source: rule-based`),
   * unavailable capabilities (report them as unavailable).
3. **Privacy by design.** No facial recognition, no identity tracking, no
   biometric storage, temporary track ids only, neutral anomaly labels.
   PRs that add identity-preserving features will be declined by policy.
4. **CPU is the reference platform.** GPU acceleration is an optimization,
   never a requirement. New runtime features must run on CPU.
5. **Testing.** Core logic needs unit tests; API changes need integration
   tests. Deterministic tests only in the default suite (mock models, temp
   databases); mark anything heavy `@pytest.mark.slow` or `requires_models`.
6. **Style.** `ruff format` + `ruff check` + `mypy` must pass (CI enforces
   this). Line length 110. Type hints at API boundaries.

## Pull requests

* Use the PR template; keep PRs focused (one feature or one fix).
* Update `docs/` when behavior, API or models change, and `CHANGELOG.md`.
* New dependencies need justification in the PR description — this project
  keeps the dependency tree small deliberately.

## Reporting bugs and security issues

Bugs → GitHub issue template. Security vulnerabilities → see SECURITY.md
(private disclosure, please).

## Areas that especially welcome contributions

* Real-dataset training recipes (NTU RGB+D 120 mapping files, licensing-safe
  dataset prep scripts) for docs/DATASETS.md.
* Additional pose/behavior analytics behind the existing neutral-label
  event framework.
* Performance work on the CPU path (batching, quantization, frame skipping).
* Frontend polish and accessibility.

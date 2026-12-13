# Development guide

## Setup

```bash
# Python 3.10.x is required (requires-python = ">=3.10,<3.11")
python3.10 -m venv .venv && source .venv/bin/activate   # Windows: py -3.10 -m venv .venv; .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt && python -m pip install -e ".[dev]"
make weights && alembic upgrade head
```

## Daily commands

```bash
make lint        # ruff check + format check
make typecheck   # mypy
make test        # unit + integration (deterministic, mocked models)
make test-all    # + system tests (auto-skip without weights)
make coverage    # --cov=app --cov=ml
make train       # retrain activity LSTM (synthetic)
```

## Conventions

* Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`,
  `perf:`, `ci:`, `build:`).
* Line length 110; `ruff format` decides style.
* Type hints at module/API boundaries; `mypy app ml` must stay green.
* Every analyzer accepts injected test doubles; default test suite is
  deterministic (mock models, temp DBs) — never download anything in tests.
* Honesty rules: no fabricated metrics; label heuristic vs learned outputs;
  keep anomaly labels neutral; no identity data anywhere.

## Adding an analyzer

1. Implement `evaluate/update(...)` returning a typed assessment.
2. Attach per-track state via `TrackedPerson.extra` (see fall detector).
3. Emit events only through `EventEngine` (cooldown + severity for free).
4. Wire into `FramePipeline.process_frame`; add unit + integration tests;
   update docs/MODELS.md if it changes behavior semantics.

## Adding an event type

Add to `EventType` + `DEFAULT_SEVERITY` + `default_message` (models.py),
add a cooldown entry in `config/default.yaml`, emit via the engine, and
extend the frontend badge mapping.

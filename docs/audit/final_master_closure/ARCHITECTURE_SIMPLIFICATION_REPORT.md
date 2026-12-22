# Architecture Simplification & QA Quality Report

**Evidence:** [`evidence/qa/architecture_debt_audit.json`](../../../evidence/qa/architecture_debt_audit.json), [`evidence/qa/test_quality_audit.json`](../../../evidence/qa/test_quality_audit.json), [`docs/architecture/SYSTEM_ARCHITECTURE.md`](../../architecture/SYSTEM_ARCHITECTURE.md)

## 1. Static `src/` Module Usage Audit (`46` Modules)

- **Active runtime transitive (`api/`, `nexus/`, `evaluation/`):** **`25`** (`21` reachable from `api/` + `4` via `nexus/`/`evaluation/`)
- **Scripts / monitoring / tools only:** **`19`**
- **Tests only:** **`0`**
- **Unimported (candidates for archival after owner review):** **`2`** (`src/evaluation/temperature_scaling.py`, `src/quantization/quantizer.py`)

## 2. Frontend Dependency Audit (`dashboard/package.json`)

- **All `4/4` runtime deps imported** (`lucide-react`, `next`, `react`, `react-dom`).
- Only `typescript-eslint` has no direct import/script reference (ESLint config helper check).

## 3. Static Test Quality Audit (`70` Files / `457` Test Functions)

- Parse errors: **`0`** | Empty tests: **`0`** | Vacuous `assert True`: **`0`** | Zero-assertion tests: **`0`** | Unmocked live network calls: **`0`**
- `14` legitimate `pytest.raises`/`pytest.fail` negative-path tests.
- `README.md` / `docs/README.md` inaccurate tech claims (`JWT`, `Argon2`, `SQLAlchemy`, `Alembic`, `15 pre-existing Mypy`): **`0` matches**.

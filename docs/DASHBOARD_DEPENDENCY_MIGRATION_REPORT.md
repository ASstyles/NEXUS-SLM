# NEXUS-SLM Dashboard Dependency Recovery & Next.js 16 Migration Report

> **TypeScript 7.0.2 Side-by-Side Addendum:** TypeScript was subsequently moved to Microsoft's official side-by-side configuration (`typescript: npm:@typescript/typescript6@^6.0.2` + `@typescript/native: npm:typescript@^7.0.2`). See [TYPESCRIPT_7_ESLINT_COMPATIBILITY_REPORT.md](./TYPESCRIPT_7_ESLINT_COMPATIBILITY_REPORT.md) for full details and CI verification.

- **Branch:** `fix/dashboard-dependency-alignment`
- **Base Commit (`origin/main`):** `2fbf5ac60dc743815cd955b512636586e9b8e290`
- **Repository:** `https://github.com/ASstyles/NEXUS-SLM`
- **Runtime Target:** Node.js `>=20.9.0` (pinned to Node.js **22 LTS** via `dashboard/.nvmrc`, `dashboard/Dockerfile`, and CI)

---

## 1. Executive Summary & Dependabot PR Disposition

Four open Dependabot pull requests against `dashboard/` were failing individually due to split React/React-DOM/TypeScript updates, TypeScript 7 vs. Next.js 14/ESLint incompatibilities, and merge conflicts after PR #18 (`lucide-react`). All four PRs are cleanly **resolved and superseded** by a single coherent migration on `fix/dashboard-dependency-alignment` (without closing or overwriting any Dependabot PR branches):

| PR | Title / Target | Branch Head SHA | Failure Root Cause on PR | Disposition on `fix/dashboard-dependency-alignment` |
|---|---|---|---|---|
| **PR #13** | `typescript` `5.9.3` → `7.0.2` (`dependabot/npm_and_yarn/dashboard/typescript-7.0.2`) | `5f675b0` | Next.js `14.2.35` dashboard build failed (`Run 46184350951`): TS 7.0.2 drops `typescript/lib/typescript.js` (ships `bin/tsc` + Go binaries only), so Next 14 reported TypeScript as not installed. Retained `2` security vulnerabilities (`1` critical, `1` high). | **Superseded:** Selected `typescript@^6.0.3` (`6.0.3` locked). Next 16 supports TS 7 via `useTypeScriptCli`, but `eslint-config-next@16.4.6` → `typescript-eslint@8.74.0` requires `>=4.8.4 <6.1.0` and crashes ESLint on TS 7.0.2. |
| **PR #14** | `react-dom` `18.3.1` → `19.3.1` & `@types/react-dom` `18.3.7` → `19.3.0` (`dependabot/npm_and_yarn/dashboard/multi-75c0a8599d`) | `21e0dd1` | `npm install` failed with `ERESOLVE` (`Run 46187316841`): `@types/react-dom@19.3.0` requires `@types/react@^19.3.0` while repo stayed on `@types/react@^18.3.3`; `react` also stayed `^18.3.1`. | **Resolved together:** Upgraded `react@19.3.1`, `react-dom@19.3.1`, `@types/react@19.3.3`, and `@types/react-dom@19.3.0` as one coordinated group. |
| **PR #19** | `react` `18.3.1` → `19.3.1` & `@types/react` `18.3.31` → `19.3.3` (`dependabot/npm_and_yarn/dashboard/multi-467026961e`) | `1fc1c00` | `npm install` failed with `ERESOLVE` (`Run 46187451273`): `react@19.3.1` and `@types/react@19.3.3` conflicted with existing `react-dom@18.3.1` and `@types/react-dom@18.3.7`. | **Resolved together:** Aligned `react` + `react-dom` (`19.3.1`) and `@types/react` (`19.3.3`) + `@types/react-dom` (`19.3.0`) with zero `ERESOLVE` or `--legacy-peer-deps`. |
| **PR #20** | `next` `14.2.35` → `16.4.6` (`dependabot/npm_and_yarn/dashboard/next-16.4.6`) | `a87c117` | `mergeable=False` (`dirty`): branched before PR #18 (`22a221c`, `lucide-react` bump) merged to `main`, causing merge conflicts in `dashboard/package.json` & `package-lock.json`; also lacked Node `>=20.9.0`, ESLint CLI migration (`next lint` removed in Next 16), React 19 type alignment, and runtime proxy handling. | **Completed:** Upgraded to `next@^16.4.6` (`16.4.6` locked) on top of latest `main` (`2fbf5ac`), migrated ESLint 9 Flat Config, Node 22 LTS, Turbopack root config, Next 16 types, and runtime API proxy. |

---

## 2. Original vs. Final Dependency Versions

### Direct & Key Transitive Packages (`dashboard/package.json` & `dashboard/package-lock.json`)

| Package | Role | Original Spec (`origin/main`) | Original Locked | Final Spec (`fix/...`) | Final Locked |
|---|---|---|---|---|---|
| `next` | Runtime | `^14.2.15` | `14.2.35` | `^16.4.6` | `16.4.6` |
| `react` | Runtime | `^18.3.1` | `18.3.1` | `^19.3.1` | `19.3.1` |
| `react-dom` | Runtime | `^18.3.1` | `18.3.1` | `^19.3.1` | `19.3.1` |
| `lucide-react` | Runtime | `^1.80.0` | `1.80.0` | `^1.80.0` | `1.83.0` |
| `postcss` *(via `next`)* | Transitive | *(via Next 14)* | `8.4.31` | *(via Next 16)* | `8.5.23` |
| `typescript` | Dev | `^5.4.5` | `5.9.3` | `^6.0.3` | `6.0.3` |
| `@types/react` | Dev | `^18.3.3` | `18.3.31` | `^19.3.3` | `19.3.3` |
| `@types/react-dom` | Dev | `^18.3.0` | `18.3.7` | `^19.3.0` | `19.3.0` |
| `@types/node` | Dev | `^20.14.0` | `20.19.43` | `^22.15.0` | `22.20.7` |
| `eslint` | Dev | *(absent)* | *(absent)* | `^9.39.5` | `9.39.5` |
| `eslint-config-next` | Dev | *(absent)* | *(absent)* | `^16.4.6` | `16.4.6` |
| `typescript-eslint` *(via `eslint-config-next`)* | Transitive Dev | *(absent)* | *(absent)* | *(via `eslint-config-next`)* | `8.74.0` |
| `@testing-library/react` | Dev (Tests) | *(absent)* | *(absent)* | `^16.3.3` | `16.3.3` |
| `@testing-library/dom` | Dev (Tests) | *(absent)* | *(absent)* | `^10.4.2` | `10.4.2` |
| `happy-dom` | Dev (Tests) | *(absent)* | *(absent)* | `^21.0.4` | `21.0.4` |
| `tsx` | Dev (Tests) | *(absent)* | *(absent)* | `^4.23.15` | `4.23.15` |

### Lockfile Notes (`dashboard/package-lock.json`)

- Regenerated cleanly with `npm install` followed by strict `npm ci` verification (`added 370 packages`, exit code `0`, zero overrides, zero `--force`, zero `--legacy-peer-deps`).
- Note on `npm ls` on npm 11 (`Windows` / optional `sharp`): `npm ls` exits `0` with `@img/sharp-wasm32@0.35.6` and `@emnapi/runtime@1.11.3` flagged as `extraneous` optional wasm fallback entries in npm 11's peer/optional graph; no peer dependency errors exist.
- Why `eslint@^9.39.5` instead of `eslint@^10`: `eslint-config-next@16.4.6` pulls `eslint-plugin-react@7.37.5` (`peer eslint: "^3 || ... || ^9.7"`), `eslint-plugin-import@2.32.0` (`^2 || ... || ^9`), and `eslint-plugin-jsx-a11y@6.10.2` (`^3 || ... || ^9`), all excluding ESLint 10.
- Why `happy-dom` + `node --test` + `tsx`: `vitest@5` and `jsdom@31` declare Node engine constraints excluding Node 20.9–22.11 (or local Node 24.x), whereas `node:test` + `tsx@4.23.15` + `happy-dom@21.0.4` + `@testing-library/react@16.3.3` supports Node `>=20.9.0` cleanly without peer conflicts.

---

## 3. React 19 Compatibility Matrix & Application Audit

Verified via `npm explain`:

| Consumer Package | Requirement | Resolved Provider | Status |
|---|---|---|---|
| `react-dom@19.3.1` | `peer react@"^19.3.1"` | `react@19.3.1` | **Compatible** |
| `@types/react-dom@19.3.0` | `peer @types/react@"^19.3.0"` | `@types/react@19.3.3` | **Compatible** |
| `next@16.4.6` | `peer react@"^18.2.0 \|\| ... \|\| ^19.0.0"`, `peer react-dom@"... \|\| ^19.0.0"` | `react@19.3.1`, `react-dom@19.3.1` | **Compatible** |
| `styled-jsx@5.1.6` | `peer react@">= 16.8.0 \|\| ... \|\| ^19.0.0-0"` | `react@19.3.1` | **Compatible** |
| `lucide-react@1.83.0` | `peer react@"^16.5.1 \|\| ... \|\| ^19.0.0"`, `peerOptional @types/react@"*"` | `react@19.3.1`, `@types/react@19.3.3` | **Compatible** |
| `@testing-library/react@16.3.3` | `peer react@"^18.0.0 \|\| ^19.0.0"`, `peer react-dom@"^18.0.0 \|\| ^19.0.0"` | `react@19.3.1`, `react-dom@19.3.1` | **Compatible** |

### Dashboard Source Audit for React 19 & Next 16

- **Hooks & React Compiler / ESLint Rules (`pages/index.tsx`):** Fixed `react-hooks/set-state-in-effect` flagged by `eslint-plugin-react-hooks@7.1.1` (bundled in `eslint-config-next@16.4.6`), removed 6 unused state variables, and eliminated all 41 `any` annotations by introducing strict domain interfaces in `dashboard/types/dashboard.ts`.
- **Rendering & JSX Transform:** Uses React 19 automatic JSX transform (`"jsx": "react-jsx"` in `dashboard/tsconfig.json`). No deprecated React DOM APIs (`ReactDOM.render`, `ReactDOM.hydrate`, `findDOMNode`, `unmountComponentAtNode`), string refs, or legacy `contextTypes`/`propTypes` exist anywhere in `dashboard/pages/`.
- **State, Loading, Error & Accessibility Fixes:** Added explicit `isInitialLoading` status feedback (`role="status"`), wired `/model` telemetry into `activeModelInfo`, added global backend connectivity alert banner (`role="alert"`), added `role="tab"` / `aria-selected` / `aria-label` accessibility attributes, fixed undefined `--text-primary` CSS variable reference to `--text-main`, and added `@keyframes spin` + responsive layout CSS media queries (`900px`, `768px`, `640px`) in `dashboard/styles/globals.css`.

---

## 4. Next.js 16 Migration Changes

1. **Node.js Runtime Enforcement (`>=20.9.0`, 22 LTS recommended):**
   - Added `"engines": { "node": ">=20.9.0" }` to `dashboard/package.json`.
   - Added `dashboard/.nvmrc` (`22`).
   - Upgraded `dashboard/Dockerfile` from old Node base to multi-stage `node:22-alpine` (`deps`, `builder`, `prod-deps` with `npm ci --omit=dev`, non-root `nextjs` UID `10001`, `HEALTHCHECK`, `CMD ["node", "node_modules/next/dist/bin/next", "start"]`).
   - Updated `.github/workflows/ci.yml` (`actions/setup-node@v7` with `node-version: "22"`, cache key `dashboard/package-lock.json`, explicit Node `>=20.9.0` assertion).
   - Documented local Node `>=20.9.0` / 22 LTS requirements in `docs/deployment.md`.
2. **Removed `next lint` CLI → ESLint 9 Flat Config:**
   - Next.js 16 removes `next lint`. Updated `dashboard/package.json` `"lint": "eslint ."` and added `dashboard/eslint.config.mjs` composing `eslint-config-next/core-web-vitals` and `eslint-config-next/typescript`.
3. **Runtime `API_BACKEND_URL` Proxy Fix (Critical Bug Discovered in E2E):**
   - **Finding:** Running E2E against compiled `next start` with a runtime `API_BACKEND_URL` revealed that `next.config.js` `async rewrites()` evaluates `process.env.API_BACKEND_URL` at **build time** (`next build`) and hardcodes `http://localhost:8000/:path*` into `.next/routes-manifest.json`. Container deployments (`docker-compose.yml`, CI container smoke test, Render) pass `API_BACKEND_URL` at runtime and would otherwise fail with `500` / `ECONNREFUSED` against `localhost:8000`.
   - **Resolution:** Moved `/api/backend/*` forwarding to a dynamic Next.js Pages API route (`dashboard/pages/api/backend/[[...path]].ts`) backed by `dashboard/lib/backendProxy.ts` (reads `process.env.API_BACKEND_URL` per request, strips hop-by-hop headers, validates path segments & origin against traversal/SSRF, supports JSON and binary PNG artifacts, preserves query params & `Authorization`, returns structured `502`/`504` JSON if upstream is down). Removed build-time `rewrites()` from `dashboard/next.config.js`, added `turbopack: { root: __dirname }`, and added `!dashboard/lib/` to root `.gitignore` (since Python's `lib/` rule had been hiding `dashboard/lib/`).
4. **TypeScript Declarations, Build & Assets:**
   - Updated `dashboard/next-env.d.ts` to Next.js 16 format (`routes.d.ts` and `root-params.d.ts` imports).
   - Updated `dashboard/tsconfig.json` (`"target": "ES2022"`, `"jsx": "react-jsx"`). Added `"typecheck": "next typegen && tsc --noEmit"` to `dashboard/package.json`.
   - Removed hardcoded `-p 3000` from `"start": "next start"` so runtime `PORT` environment overrides work cleanly.
   - Created `dashboard/public/favicon.ico` (preventing missing `public/` directory error during Docker `COPY --from=builder /app/public ./public` and eliminating 404 favicon requests).

---

## 5. TypeScript Compatibility Investigation

- **Why PR #13 (`typescript@7.0.2`) failed:** TypeScript 7.0.2 removes `typescript/lib/typescript.js` and ships only `bin/tsc` backed by native `@typescript/typescript-*` binaries. Next.js `14.2.35` checks for legacy compiler APIs and reported TypeScript as uninstalled.
- **Why `typescript@7.0.2` still breaks under Next.js `16.4.6`:** While Next.js `16.4.6` supports TS 7 via `useTypeScriptCli`, `eslint-config-next@16.4.6` depends on `typescript-eslint@8.74.0`, whose packages (`@typescript-eslint/eslint-plugin`, `@typescript-eslint/parser`, `@typescript-eslint/project-service`) declare `peerDependencies: { "typescript": ">=4.8.4 <6.1.0" }` and abort at runtime on TypeScript 7 (`typescript-eslint does not support TS 7.0.`).
- **Selected Version (`typescript@^6.0.3`, locked `6.0.3`):** Newest stable TypeScript release natively compatible with both `next@16.4.6` (with `next typegen` + `tsc --noEmit`) and `eslint-config-next@16.4.6` / `typescript-eslint@8.74.0`, without suppressing type checks or peer rules.

---

## 6. Security Audit (`npm audit`) & Resolution

- **Baseline Vulnerabilities (`origin/main` & PR #13):**
  - `next@14.2.35` (**Critical**): 26 advisories including `GHSA-p293-qw3h-jr36`, `GHSA-2xp9-vwfh-vxw4`, `GHSA-2464-fhr4-w9xw`, `GHSA-p9j2-gv94-2wf4`, `GHSA-pc58-hwjq-p385`.
  - `postcss@8.4.31` via `next` (**High**): advisories `GHSA-qx2v-qp2m-jg93`, `GHSA-6g55-p6wh-862q`, `GHSA-fxqj-rqcc-2cmp`, `GHSA-r28c-9q8g-f849`.
- **Final State (`fix/dashboard-dependency-alignment`):** Upgrading to `next@16.4.6` brought `postcss@8.5.23`. Running both `npm audit` and `npm audit --omit=dev` cleanly returns **`found 0 vulnerabilities`**.

---

## 7. Files Created & Modified

### Modified Files
- `.gitignore` — added `*.tsbuildinfo` and `!dashboard/lib/` exception
- `.github/workflows/ci.yml` — added `fix/**` push trigger, Node 22 LTS + `npm ci` + `npm ls --depth=0` + `npm audit` + `npm audit --omit=dev` + `lint` + `tsc --noEmit` + `typecheck` + `test` + `build` in `build-dashboard`, and added `Build & Verify Dashboard Production Container with Live API` in `docker-production-smoke`
- `docker-compose.yml` — added `healthcheck` on `nexus-dashboard`
- `docs/deployment.md` — added Node.js `>=20.9.0` (22 LTS) local dashboard setup steps
- `dashboard/package.json` — aligned scripts, `engines.node`, React 19, Next 16, TS 6.0.3, ESLint 9, and regression test devDependencies
- `dashboard/package-lock.json` — clean regenerated lockfile
- `dashboard/next.config.js` — added `turbopack.root`, removed build-time `rewrites()`
- `dashboard/next-env.d.ts` — Next.js 16 type declarations
- `dashboard/tsconfig.json` — `"target": "ES2022"`, `"jsx": "react-jsx"`
- `dashboard/Dockerfile` — `node:22-alpine`, strict `npm ci`, separated `prod-deps`, non-root user, `HEALTHCHECK`, dynamic `$PORT` startup
- `dashboard/pages/index.tsx` — strict TypeScript typing, React 19 hook compliance, initial loading/error UI, `/model` integration, CSS var & ARIA fixes, responsive classes
- `dashboard/styles/globals.css` — responsive layout classes/breakpoints (`900px`, `768px`, `640px`) and `@keyframes spin`

### Created Files
- `dashboard/.nvmrc`
- `dashboard/.dockerignore`
- `dashboard/eslint.config.mjs`
- `dashboard/lib/backendProxy.ts`
- `dashboard/pages/api/backend/[[...path]].ts`
- `dashboard/public/favicon.ico`
- `dashboard/types/dashboard.ts`
- `dashboard/tests/setup-env.mjs`
- `dashboard/tests/dashboard.test.tsx`
- `scripts/deployment/verify_dashboard_e2e.py`
- `docs/DASHBOARD_DEPENDENCY_MIGRATION_REPORT.md`

---

## 8. Tests, Checks & Build Verification

### Frontend & E2E Checks (Executed on Latest State)

| Check | Command | Result | Notes |
|---|---|---|---|
| Clean lockfile install | `npm ci` (in `dashboard/`) | **PASS** | `added 370 packages`, exit `0` |
| Dependency tree | `npm ls` / `npm ls --depth=0` | **PASS** | Exit `0` (npm 11 marks optional `@img/sharp-wasm32` / `@emnapi/runtime` `extraneous`) |
| Security audit (all) | `npm audit` | **PASS** | `found 0 vulnerabilities` |
| Security audit (prod) | `npm audit --omit=dev` | **PASS** | `found 0 vulnerabilities` |
| ESLint | `npm run lint` (`eslint .`) | **PASS** | `0 errors`, 5 non-blocking `@next/next/no-img-element` warnings in `pages/index.tsx` |
| TypeScript | `npx tsc --noEmit` & `npm run typecheck` | **PASS** | `✓ Types generated successfully`, exit `0` |
| Dashboard regression tests | `npm test` (`node --import tsx --import ./tests/setup-env.mjs --test tests/dashboard.test.tsx`) | **PASS** | `6/6` passed (`0` failed, `0` skipped) under React 19 SSR + Happy DOM |
| Production build | `npm run build` (`next build`) | **PASS** | Compiled under Next.js `16.4.6` (Turbopack); routes `/`, `/_app`, `/404` (`Static`), `/api/backend/[[...path]]` (`Dynamic`) |
| Compiled Server + FastAPI E2E | `.\.venv\Scripts\python.exe scripts\deployment\verify_dashboard_e2e.py` | **PASS** | Verified `PORT=60203` + `API_BACKEND_URL=http://127.0.0.1:60202`: `/`, `/favicon.ico`, `/404`, all 9 `/api/backend/*` JSON routes, PNG artifact binary (`/api/backend/artifacts/cost_comparison.png`), `POST /predict` (`200` + `422`), `POST /model/rollback` (`401` + `200`) |
| Live Chrome DevTools UI check | Chrome DevTools MCP (`http://localhost:13000/`) | **BLOCKED** | `DevToolsActivePort` missing (Chrome remote debugging not active on host) |

### Production Build Output (`npm run build`)

```text
▲ Next.js 16.4.6 (Turbopack)
✓ Running next.config.js took 40ms

  Running TypeScript ...
  Finished TypeScript in 1903ms ...
  Creating an optimized production build ...
✓ Compiled successfully in 348ms
  Collecting page data using 6 workers ...
  Generating static pages using 6 workers (0/3) ...
✓ Generating static pages using 6 workers (3/3) in 1156ms
  Finalizing page optimization ...

Route (pages)
┌ ○ /
├   /_app
├ ○ /404
└ ƒ /api/backend/[[...path]]

○  (Static)   prerendered as static content
ƒ  (Dynamic)  server-rendered on demand
```

### Backend & Governance Checks (Executed on Repository State)

| Check | Command | Result | Notes |
|---|---|---|---|
| Python lint | `.\.venv\Scripts\ruff.exe check src api nexus tests` | **PASS** | `All checks passed!` |
| Python static types | `.\.venv\Scripts\mypy.exe nexus src/utils/hashing.py src/inference/policy.py src/inference/rules.py --ignore-missing-imports --follow-imports=silent` | **PASS** | `Success: no issues found in 14 source files` |
| Python test suite | `.\.venv\Scripts\python.exe -m pytest -v --tb=short --cov=src --cov=api --cov=nexus --cov-fail-under=60` | **PASS** *(1 skipped)* | `277 passed, 1 skipped` (`test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit` skipped due to no local Redis daemon), coverage `66.08%` |
| Canonical dataset/report integrity | `.\.venv\Scripts\python.exe -m nexus validate-results` & `generate-reports` | **PASS** | `updated_files: []`, `git diff --exit-code` clean |
| Security & safety audits | `scripts/deployment/run_security_audit.py` & `scripts/evaluation/run_multilingual_and_safety_audit.py` | **PASS** | `Overall Security Status: PASS`, `0` secrets findings, `0` safety false negatives |

---

## 9. Docker Validation & GitHub Actions CI Status

- **Local Docker Build & Container Smoke Test:** **NOT RUN** locally (`docker` CLI is not installed on the Windows host).
- **CI Container & Pipeline Validation (Verified Green):**
  - **Workflow Run:** [`46193897673`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46193897673) on `fix/dashboard-dependency-alignment` (`95b3612`) — **`completed / success`**
  - [`Quality, Security, & Test Suite (Python 3.10)`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46193897673/job/141130640434): **PASS**
  - [`Quality, Security, & Test Suite (Python 3.11)`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46193897673/job/141130640423): **PASS**
  - [`Quality, Security, & Test Suite (Python 3.12)`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46193897673/job/141130640212): **PASS**
  - [`Quality, Security, & Test Suite (Python 3.13)`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46193897673/job/141130640457): **PASS**
  - [`Build, Lint, Audit & Test Next.js Dashboard`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46193897673/job/141132406680): **PASS** (Node 22 LTS, `npm ci`, `npm ls --depth=0`, `npm audit`, `npm audit --omit=dev`, `npm run lint`, `npx tsc --noEmit`, `npm run typecheck`, `npm test`, `npm run build`)
  - [`Multi-Stage Docker, Compose & Non-Root Container Audit`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46193897673/job/141132406705): **PASS** (`Validate Docker Compose Stack Definition`, `Build Multi-Stage Production API Image`, `Scan Container Image for Vulnerabilities (Trivy)`, `Container Non-Root, Redis Rate Limit & Auth Gate Verification`, `Build & Verify Dashboard Production Container with Live API` with custom `PORT=3100`, non-root UID, zero devDependencies, live `API_BACKEND_URL`, and `HEALTHCHECK` healthy)
- **Superseded Dependabot Reference PRs & Runs (Kept Open & Unmodified):**
  - PR #13: <https://github.com/ASstyles/NEXUS-SLM/pull/13> (`open`, head `5f675b0`, failed Workflow Run `46184350951`)
  - PR #14: <https://github.com/ASstyles/NEXUS-SLM/pull/14> (`open`, head `21e0dd1`, failed Workflow Run `46187316841`)
  - PR #19: <https://github.com/ASstyles/NEXUS-SLM/pull/19> (`open`, head `1fc1c00`, failed Workflow Run `46187451273`)
  - PR #20: <https://github.com/ASstyles/NEXUS-SLM/pull/20> (`open`, `mergeable=False`, `dirty`, head `a87c117`)
- **Create Draft PR URL:** <https://github.com/ASstyles/NEXUS-SLM/pull/new/fix/dashboard-dependency-alignment> (`gh` CLI is not installed on the local host to open it from terminal).

---

## 10. Remaining Risks & Limitations

1. **`eslint@9.39.5` Upstream Deprecation Notice:** `npm ci` logs `npm warn deprecated eslint@9.39.5`. Moving to ESLint 10 is currently blocked upstream because `eslint-config-next@16.4.6` depends on `eslint-plugin-react@7.37.5` (`peer eslint <=9.x`), `eslint-plugin-import@2.32.0`, and `eslint-plugin-jsx-a11y@6.10.2`. Upgrade to ESLint 10 once `eslint-config-next` updates those plugins.
2. **TypeScript 7 Deferral:** Re-evaluate `typescript@7.x` once `typescript-eslint` publishes stable TS 7 support in `peerDependencies`.
3. **ESLint `<img>` Warnings:** Five `@next/next/no-img-element` warnings remain in `dashboard/pages/index.tsx` for backend-served matplotlib PNG artifacts (`/api/backend/artifacts/*.png`); kept `<img>` tags to preserve existing behavior and avoid configuring image optimization domains for dynamic backend proxies.
4. **Local Docker & Chrome DevTools Coverage:** Local Docker execution (`NOT RUN`) and interactive Chrome DevTools verification (`BLOCKED`) could not execute directly on this host; Docker builds/healthchecks are enforced by GitHub Actions CI.

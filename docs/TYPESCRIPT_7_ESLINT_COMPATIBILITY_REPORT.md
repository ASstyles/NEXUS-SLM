# NEXUS-SLM TypeScript 7.0.2 / `typescript-eslint` Side-by-Side Compatibility Report

- **Branch:** `fix/dashboard-dependency-alignment`
- **Repository:** `https://github.com/ASstyles/NEXUS-SLM`
- **Dashboard Directory:** `dashboard/` (`nexus-slm-dashboard@1.0.0`)
- **Framework / Node Runtime:** `next@16.4.6`, `react@19.3.1`, `react-dom@19.3.1`, `Node.js >=20.9.0` (CI Node 22 LTS)

---

## 1. Root Cause Analysis

### Primary Failure (`typescript@7.0.2` + `typescript-eslint`)

When TypeScript `7.0.2` is installed directly under the `typescript` package name, ESLint fails during `npm run lint` (`eslint .`) with:

```text
Error:
typescript-eslint does not support TS 7.0.
```

via the dependency chain:

```text
eslint-config-next@16.4.6
  └── typescript-eslint
        └── @typescript-eslint/typescript-estree
              └── require("typescript")   # fails: TS 7.0 drops JS compiler API (`lib/typescript.js`)
```

TypeScript `7.0.2` ships only the native Go CLI compiler (`bin/tsc` + platform `@typescript/typescript-*` packages) and does not expose the legacy TypeScript JavaScript compiler API required by `typescript-eslint` (`peerDependencies.typescript: ">=4.8.4 <6.1.0"`).

### Secondary Ecosystem Findings Uncovered During Verification

1. **Nested `@typescript/native@7.1.0-dev` `EBADPLATFORM` bug in `npm ci` (`typescript-eslint@8.73.0+`):**
   - `@typescript-eslint/typescript-estree@8.73.0` and `8.74.0` declare `peerOptional @typescript/native: "npm:typescript@>=7.1.0-dev.20261009.1 || >=7.1.0-beta <7.1.0-dev"`.
   - When the root project defines `"@typescript/native": "npm:typescript@^7.0.2"`, `npm@11` attempts to satisfy that optional peer by nesting `@typescript/native@7.1.0-dev.20261128.1` inside `typescript-eslint`, **omitting `"optional": true`** on the nested platform binaries (e.g. `@typescript/typescript-darwin-arm64@7.1.0-dev.20261128.1`) in `package-lock.json`.
   - Running `npm ci` then fails across platforms with `npm error code EBADPLATFORM`.
   - Pinning `"typescript-eslint": "~8.72.2"` (within `eslint-config-next@16.4.6`'s `"^8.56.0"` range) resolves `8.72.2`, which requires only `typescript: ">=4.8.4 <6.1.0"` and eliminates the conflicting `7.1.0-dev` optional peer entirely.

2. **Transitive `minimatch` Moderate Advisory in `@typescript-eslint/typescript-estree@8.72.2` (`GHSA-g3hv-75wg-m249`):**
   - `typescript-estree@8.72.2` specifies `"minimatch": "^10.2.2"` (`10.2.6`), which is flagged by `npm audit` for `GHSA-g3hv-75wg-m249` (`minimatch 7.0.0 - 11.0.0`, fixed in `>=11.0.1` / `11.0.9`, already bumped by `8.73.0+`).
   - Added a narrow security-only override (`"@typescript-eslint/typescript-estree": { "minimatch": "^11.0.9" }`) affecting zero peer dependencies, restoring `found 0 vulnerabilities` in both `npm audit` and `npm audit --omit=dev`.

---

## 2. Package Aliases & Scripts (`dashboard/package.json`)

```json
{
  "scripts": {
    "dev": "next dev -p 3000",
    "build": "next build",
    "start": "next start",
    "lint": "eslint .",
    "typecheck": "tsc --noEmit",
    "test": "node --import tsx --import ./tests/setup-env.mjs --test tests/dashboard.test.tsx"
  },
  "devDependencies": {
    "@testing-library/dom": "^10.4.2",
    "@testing-library/react": "^16.3.3",
    "@types/node": "^22.15.0",
    "@types/react": "^19.3.3",
    "@types/react-dom": "^19.3.0",
    "@typescript/native": "npm:typescript@^7.0.2",
    "eslint": "^9.39.5",
    "eslint-config-next": "^16.4.6",
    "happy-dom": "^21.0.4",
    "tsx": "^4.23.15",
    "typescript": "npm:@typescript/typescript6@^6.0.2",
    "typescript-eslint": "~8.72.2"
  },
  "overrides": {
    "@typescript-eslint/typescript-estree": {
      "minimatch": "^11.0.9"
    }
  }
}
```

### Compiler, API & Next.js Binary Resolution Behaviour

| Component / Command | Package Resolved | Resolved Version | Executable / Entry | Notes |
|---|---|---|---|---|
| `require('typescript').version` | `@typescript/typescript6` (`6.0.2` wrapper → `@typescript/old`) | **`6.0.3`** | `node_modules/typescript/lib/typescript.js` | Used by `eslint-config-next` & `typescript-eslint@8.72.2`; zero `@typescript/native` JS loaded |
| `npx tsc --version` / `npm run typecheck` | `@typescript/native` (`npm:typescript@^7.0.2`) | **`Version 7.0.2`** | `node_modules/@typescript/native/bin/tsc` | Native Go compiler checks the entire TypeScript project cleanly (`tsc --noEmit`) |
| `npx tsc6 --version` | `@typescript/typescript6` | **`Version 6.0.3`** | `node_modules/typescript/bin/tsc6` | Compatibility TS 6 CLI binary (`bin: { tsc6: './bin/tsc6' }`) |
| `npm run build` (`next build`) | `next@16.4.6` → `typescript/package.json` | **`6.0.2` pkg / `6.0.3` CLI** | `node_modules/typescript/bin/tsc6` | Verified in `next/dist/lib/typescript/runTypeScriptCli.js`: Next 16 resolves `bin.tsc` or `/^tsc\d+$/` (`tsc6`) dynamically, so `next build` works natively without custom `next.config.js` workarounds |

Also verified `tsc --noEmit --skipLibCheck false` (`rc=0`) and `tsc --noEmit --strict` (`rc=0`) under TypeScript `7.0.2`.

---

## 3. Verified Dependency Tree

```text
nexus-slm-dashboard@1.0.0 C:\Users\avira\Desktop\NEXUS-SLM\dashboard
+-- @typescript/native@npm:typescript@7.0.2
+-- eslint-config-next@16.4.6
| +-- typescript-eslint@8.72.2 deduped
| `-- typescript@npm:@typescript/typescript6@6.0.2 deduped
+-- typescript-eslint@8.72.2
| +-- @typescript-eslint/eslint-plugin@8.72.2
| | +-- @typescript-eslint/type-utils@8.72.2
| | | +-- @typescript-eslint/typescript-estree@8.72.2 deduped
| | | `-- typescript@npm:@typescript/typescript6@6.0.2 deduped
| | +-- ts-api-utils@2.5.0
| | | `-- typescript@npm:@typescript/typescript6@6.0.2 deduped
| | `-- typescript@npm:@typescript/typescript6@6.0.2 deduped
| +-- @typescript-eslint/parser@8.72.2
| | +-- @typescript-eslint/typescript-estree@8.72.2 deduped
| | `-- typescript@npm:@typescript/typescript6@6.0.2 deduped
| +-- @typescript-eslint/typescript-estree@8.72.2
| | +-- @typescript-eslint/project-service@8.72.2
| | | `-- typescript@npm:@typescript/typescript6@6.0.2 deduped
| | +-- @typescript-eslint/tsconfig-utils@8.72.2
| | | `-- typescript@npm:@typescript/typescript6@6.0.2 deduped
| | `-- typescript@npm:@typescript/typescript6@6.0.2 deduped
| +-- @typescript-eslint/utils@8.72.2
| | +-- @typescript-eslint/typescript-estree@8.72.2 deduped
| | `-- typescript@npm:@typescript/typescript6@6.0.2 deduped
| `-- typescript@npm:@typescript/typescript6@6.0.2 deduped
`-- typescript@npm:@typescript/typescript6@6.0.2
```

- Notice: `eslint` uses `minimatch@3.1.5` cleanly, while `@typescript-eslint/typescript-estree@8.72.2` uses `minimatch@11.0.9`.
- `npm ls` exits `0` (on npm 11 on Windows, optional `@img/sharp-wasm32@0.35.6` and `@emnapi/runtime@1.11.3` display as `extraneous` without peer errors).

---

## 4. Local Validation Results (Clean Post-Lockfile State)

| Check | Command | Result | Notes |
|---|---|---|---|
| Clean lockfile install | `npm ci` | **PASS** | `added 373 packages`, exit `0`, zero `EBADPLATFORM` / `ERESOLVE` |
| TS 6 API check | `node -p "require('typescript').version"` | **PASS** | `6.0.3` |
| TS 7 CLI check | `npx tsc --version` | **PASS** | `Version 7.0.2` |
| TS 6 CLI check | `npx tsc6 --version` | **PASS** | `Version 6.0.3` |
| Dependency tree | `npm ls ...` & `npm ls` | **PASS** | Exit `0` |
| Security audit | `npm audit` & `npm audit --omit=dev` | **PASS** | `found 0 vulnerabilities` on both |
| ESLint | `npm run lint` (`eslint .`) | **PASS** | `0 errors`, 5 non-blocking `@next/next/no-img-element` warnings |
| TypeScript 7 check | `npm run typecheck` (`tsc --noEmit`) | **PASS** | Exit `0` even with clean workspace (`.next/` absent) |
| Next.js production build | `npm run build` (`next build`) | **PASS** | Next.js `16.4.6` (Turbopack); `/`, `/_app`, `/404`, `ƒ /api/backend/[[...path]]` |
| Regression unit tests | `npm test` | **PASS** | `6/6` passed (`0` failed, `0` skipped) |
| Live E2E (`next start` + FastAPI) | `.\.venv\Scripts\python.exe scripts\deployment\verify_dashboard_e2e.py` | **PASS** | `PORT=51228` + FastAPI `51227` verified `/`, `/favicon.ico`, `/404`, all 9 `/api/backend/*` routes, PNG artifact, `/predict`, `/model/rollback` |

---

## 5. GitHub Actions CI Updates & Status

Updated `.github/workflows/ci.yml` (`build-dashboard` job):
1. Runs `npm ci`, `npm ls typescript @typescript/native @typescript/typescript6 typescript-eslint @typescript-eslint/typescript-estree eslint-config-next`, and full `npm ls`.
2. Explicitly asserts `require('typescript').version` starts with `6.`, `npx tsc --version` contains `7.0.`, and `npx tsc6 --version` contains `6.`.
3. Runs `npm audit` and `npm audit --omit=dev` (zero vulnerabilities required).
4. Runs `npm run lint`, `npm run typecheck`, `npm test`, and `npm run build` without ignoring exit codes.
5. Preserves Python 3.10–3.13 quality/security/test matrix and `docker-production-smoke` jobs (`Build & Verify Dashboard Production Container with Live API`).

- **Verified CI Run (`6320578`):** [`46243801024`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46243801024) — **`completed / success`**
  - [`Quality, Security, & Test Suite (Python 3.10)`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46243801024/job/141286289542): **PASS**
  - [`Quality, Security, & Test Suite (Python 3.11)`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46243801024/job/141286289382): **PASS**
  - [`Quality, Security, & Test Suite (Python 3.12)`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46243801024/job/141286289525): **PASS**
  - [`Quality, Security, & Test Suite (Python 3.13)`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46243801024/job/141286289551): **PASS**
  - [`Build, Lint, Audit & Test Next.js Dashboard`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46243801024/job/141287964747): **PASS** (`Validate Node.js Runtime Version`, `Install Dashboard Dependencies`, `Verify Side-by-Side TypeScript 6 & TypeScript 7 Resolution`, `Security Audit (npm audit)`, `Lint, Typecheck, Test & Build Dashboard`)
  - [`Multi-Stage Docker, Compose & Non-Root Container Audit`](https://github.com/ASstyles/NEXUS-SLM/actions/runs/46243801024/job/141287964874): **PASS** (`Validate Docker Compose Stack Definition`, `Build Multi-Stage Production API Image`, `Scan Container Image for Vulnerabilities (Trivy)`, `Container Non-Root, Redis Rate Limit & Auth Gate Verification`, `Build & Verify Dashboard Production Container with Live API`)

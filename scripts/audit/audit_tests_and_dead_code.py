"""Static QA & architecture debt auditor for NEXUS-SLM (Workstreams H & J).

Inspects:
1. All `tests/test_*.py` files for:
   - test function count (sync & async, module-level & class methods)
   - empty tests (`pass` / `...` / docstring-only)
   - vacuous assertions (`assert True`, `assert not False`, constant truthy asserts)
   - zero-assertion test functions (distinguishing raw zero-`assert` vs zero-`assert`/raises/fail/helper)
   - heavy mocking (`mock`, `patch`, `MagicMock`, `AsyncMock`, `monkeypatch` counts)
   - live network calls (`requests.*`, `urllib.request.urlopen`, `httpx.*` outside mocks)
2. Active runtime (`api/main.py`, `api/shadow.py`, `api/reviewer_portal.py`, plus all of
   `api/`, `nexus/`, `evaluation/`) vs `scripts/` vs `tests/`-only vs unimported `src/` modules.
3. `dashboard/package.json` dependencies vs actual imports across `dashboard/`.
4. `README.md` and `docs/README.md` claims referencing `JWT`, `Argon2`, `SQLAlchemy`,
   `Alembic`, or `15 pre-existing Mypy`.

Writes JSON reports to:
  - `evidence/qa/test_quality_audit.json`
  - `evidence/qa/architecture_debt_audit.json`
"""

from __future__ import annotations

import ast
import json
import re
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
TEST_AUDIT_OUT = ROOT / "evidence" / "qa" / "test_quality_audit.json"
ARCH_AUDIT_OUT = ROOT / "evidence" / "qa" / "architecture_debt_audit.json"

MOCK_IDENTIFIERS = {"mock", "patch", "MagicMock", "AsyncMock", "NonCallableMock", "monkeypatch"}
NETWORK_ATTR_CALLS = {
    ("requests", "get"),
    ("requests", "post"),
    ("requests", "put"),
    ("requests", "patch"),
    ("requests", "delete"),
    ("requests", "head"),
    ("requests", "request"),
    ("httpx", "get"),
    ("httpx", "post"),
    ("httpx", "put"),
    ("httpx", "patch"),
    ("httpx", "delete"),
    ("httpx", "request"),
    ("urllib", "urlopen"),
}
NETWORK_CHAIN_SUFFIXES = (
    "urllib.request.urlopen",
    "urllib.request.urlretrieve",
    "http.client.HTTPConnection",
    "http.client.HTTPSConnection",
)
ASSERT_HELPER_NAMES = {
    "raises",
    "fail",
    "warns",
    "deprecated_call",
}
README_FLAG_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("JWT", re.compile(r"\bjwt\b", re.IGNORECASE)),
    ("Argon2", re.compile(r"\bargon2\b", re.IGNORECASE)),
    ("SQLAlchemy", re.compile(r"\bsqlalchemy\b", re.IGNORECASE)),
    ("Alembic", re.compile(r"\balembic\b", re.IGNORECASE)),
    ("15 pre-existing Mypy", re.compile(r"15\s+pre-?existing\s+mypy", re.IGNORECASE)),
]


def _dotted_name(node: ast.AST) -> str:
    parts: List[str] = []
    cur: Optional[ast.AST] = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _is_docstring_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_empty_body(stmts: List[ast.stmt]) -> bool:
    meaningful = [s for s in stmts if not _is_docstring_expr(s)]
    if not meaningful:
        return True
    for s in meaningful:
        if isinstance(s, ast.Pass):
            continue
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis:
            continue
        return False
    return True


def _is_vacuous_assert(node: ast.Assert) -> bool:
    test = node.test
    if isinstance(test, ast.Constant):
        return bool(test.value) is True
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and isinstance(test.operand, ast.Constant):
        return bool(test.operand.value) is False
    return False


def _is_mock_with_context(with_node: ast.With | ast.AsyncWith) -> bool:
    for item in with_node.items:
        ctx = _dotted_name(item.context_expr.func) if isinstance(item.context_expr, ast.Call) else _dotted_name(item.context_expr)
        if any(tok in ctx for tok in ("patch", "mock", "monkeypatch")):
            return True
    return False


def _function_has_mock_decorator(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        name = _dotted_name(dec.func) if isinstance(dec, ast.Call) else _dotted_name(dec)
        if any(tok in name for tok in ("patch", "mock")):
            return True
    return False


def _analyze_test_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    rel_path: str,
) -> Dict[str, Any]:
    is_empty = _is_empty_body(fn.body)
    assert_count = 0
    vacuous_assert_lines: List[int] = []
    pytest_check_count = 0
    unittest_assert_count = 0
    helper_assert_calls = 0
    mock_refs = 0
    network_calls_outside_mock: List[Dict[str, Any]] = []
    network_calls_inside_mock: List[Dict[str, Any]] = []

    fn_has_mock_dec = _function_has_mock_decorator(fn)
    monkeypatch_arg = any(a.arg == "monkeypatch" for a in fn.args.args + fn.args.kwonlyargs)

    def _walk(node: ast.AST, in_mock_ctx: bool) -> None:
        nonlocal assert_count, pytest_check_count, unittest_assert_count, helper_assert_calls, mock_refs
        if isinstance(node, (ast.With, ast.AsyncWith)):
            next_mock = in_mock_ctx or _is_mock_with_context(node)
            for item in node.items:
                _walk(item.context_expr, in_mock_ctx)
                # Detect pytest.raises / pytest.warns context managers
                if isinstance(item.context_expr, ast.Call):
                    dotted = _dotted_name(item.context_expr.func)
                    if dotted in {"pytest.raises", "pytest.warns", "pytest.deprecated_call"} or item.context_expr.func.__dict__.get("attr") in {"raises", "warns"}:
                        pytest_check_count += 1
            for stmt in node.body:
                _walk(stmt, next_mock)
            return

        if isinstance(node, ast.Assert):
            assert_count += 1
            if _is_vacuous_assert(node):
                vacuous_assert_lines.append(node.lineno)
        elif isinstance(node, ast.Call):
            dotted = _dotted_name(node.func)
            leaf = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            if dotted in {"pytest.raises", "pytest.fail", "pytest.warns"} or leaf in ASSERT_HELPER_NAMES and dotted.startswith("pytest."):
                pytest_check_count += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr.startswith("assert"):
                unittest_assert_count += 1
            elif leaf.startswith("assert_") or leaf.startswith("_assert"):
                helper_assert_calls += 1

            # Check mock references
            if leaf in {"patch", "MagicMock", "AsyncMock", "Mock", "NonCallableMock", "object", "dict", "multiple"} and (
                "mock" in dotted.lower() or "patch" in dotted.lower() or leaf in {"MagicMock", "AsyncMock", "Mock", "NonCallableMock", "patch"}
            ):
                mock_refs += 1
            elif dotted.startswith("monkeypatch."):
                mock_refs += 1

            # Check direct network calls
            parts = dotted.split(".")
            is_net = False
            if len(parts) == 2 and (parts[0], parts[1]) in NETWORK_ATTR_CALLS:
                is_net = True
            elif any(dotted == suf or dotted.endswith(suf) for suf in NETWORK_CHAIN_SUFFIXES):
                is_net = True
            if is_net:
                entry = {"line": node.lineno, "call": dotted}
                if in_mock_ctx or fn_has_mock_dec:
                    network_calls_inside_mock.append(entry)
                else:
                    network_calls_outside_mock.append(entry)

        elif isinstance(node, ast.Name) and node.id in MOCK_IDENTIFIERS:
            mock_refs += 1

        for child in ast.iter_child_nodes(node):
            _walk(child, in_mock_ctx)

    for stmt in fn.body:
        _walk(stmt, in_mock_ctx=False)

    total_checks = assert_count + pytest_check_count + unittest_assert_count + helper_assert_calls
    return {
        "file": rel_path,
        "name": fn.name,
        "line": fn.lineno,
        "is_async": isinstance(fn, ast.AsyncFunctionDef),
        "is_empty": is_empty,
        "assert_count": assert_count,
        "pytest_check_count": pytest_check_count,
        "unittest_assert_count": unittest_assert_count,
        "helper_assert_calls": helper_assert_calls,
        "zero_raw_assert": assert_count == 0,
        "zero_any_assertion": total_checks == 0,
        "vacuous_assert_lines": vacuous_assert_lines,
        "mock_references": mock_refs,
        "uses_mock_decorator": fn_has_mock_dec,
        "uses_monkeypatch_fixture": monkeypatch_arg,
        "network_calls_outside_mock": network_calls_outside_mock,
        "network_calls_inside_mock": network_calls_inside_mock,
    }


def audit_tests() -> Dict[str, Any]:
    test_files = sorted((ROOT / "tests").glob("test_*.py"))
    file_reports: List[Dict[str, Any]] = []
    empty_tests: List[Dict[str, Any]] = []
    vacuous_tests: List[Dict[str, Any]] = []
    zero_assertion_tests: List[Dict[str, Any]] = []
    zero_raw_assert_tests: List[Dict[str, Any]] = []
    heavy_mock_tests: List[Dict[str, Any]] = []
    network_call_tests: List[Dict[str, Any]] = []
    parse_errors: List[Dict[str, str]] = []

    total_test_functions = 0
    total_mock_refs = 0

    for tf in test_files:
        rel = tf.relative_to(ROOT).as_posix()
        src_text = tf.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src_text, filename=rel)
        except SyntaxError as exc:
            parse_errors.append({"file": rel, "error": str(exc)})
            continue

        file_mock_imports = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "mock" in alias.name.lower():
                        file_mock_imports += 1
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "mock" in mod.lower():
                    file_mock_imports += 1

        funcs: List[ast.FunctionDef | ast.AsyncFunctionDef] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                funcs.append(node)
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                        funcs.append(item)

        fn_results = [_analyze_test_function(fn, rel) for fn in funcs]
        total_test_functions += len(fn_results)

        file_mock_refs = file_mock_imports + sum(r["mock_references"] for r in fn_results)
        total_mock_refs += file_mock_refs

        for r in fn_results:
            if r["is_empty"]:
                empty_tests.append({"file": r["file"], "name": r["name"], "line": r["line"]})
            if r["vacuous_assert_lines"]:
                vacuous_tests.append({"file": r["file"], "name": r["name"], "lines": r["vacuous_assert_lines"]})
            if r["zero_any_assertion"]:
                zero_assertion_tests.append({"file": r["file"], "name": r["name"], "line": r["line"], "is_empty": r["is_empty"]})
            if r["zero_raw_assert"]:
                zero_raw_assert_tests.append({
                    "file": r["file"],
                    "name": r["name"],
                    "line": r["line"],
                    "pytest_check_count": r["pytest_check_count"],
                    "unittest_assert_count": r["unittest_assert_count"],
                    "helper_assert_calls": r["helper_assert_calls"],
                })
            if r["mock_references"] >= 5:
                heavy_mock_tests.append({
                    "file": r["file"],
                    "name": r["name"],
                    "line": r["line"],
                    "mock_references": r["mock_references"],
                    "uses_mock_decorator": r["uses_mock_decorator"],
                    "uses_monkeypatch_fixture": r["uses_monkeypatch_fixture"],
                })
            if r["network_calls_outside_mock"]:
                network_call_tests.append({
                    "file": r["file"],
                    "name": r["name"],
                    "line": r["line"],
                    "calls": r["network_calls_outside_mock"],
                })

        file_reports.append({
            "file": rel,
            "test_function_count": len(fn_results),
            "empty_tests": sum(1 for r in fn_results if r["is_empty"]),
            "vacuous_assert_tests": sum(1 for r in fn_results if r["vacuous_assert_lines"]),
            "zero_raw_assert_tests": sum(1 for r in fn_results if r["zero_raw_assert"]),
            "zero_any_assertion_tests": sum(1 for r in fn_results if r["zero_any_assertion"]),
            "mock_import_count": file_mock_imports,
            "mock_reference_count": file_mock_refs,
            "network_calls_outside_mock_count": sum(len(r["network_calls_outside_mock"]) for r in fn_results),
        })

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "tests/test_*.py",
        "summary": {
            "total_test_files": len(test_files),
            "total_test_functions": total_test_functions,
            "parse_errors": len(parse_errors),
            "empty_test_count": len(empty_tests),
            "vacuous_assert_test_count": len(vacuous_tests),
            "zero_any_assertion_test_count": len(zero_assertion_tests),
            "zero_raw_assert_test_count": len(zero_raw_assert_tests),
            "heavy_mock_test_count_ge_5": len(heavy_mock_tests),
            "total_mock_references": total_mock_refs,
            "network_calls_outside_mock_test_count": len(network_call_tests),
        },
        "findings": {
            "empty_tests": empty_tests,
            "vacuous_assert_tests": vacuous_tests,
            "zero_any_assertion_tests": zero_assertion_tests,
            "zero_raw_assert_tests_sample": zero_raw_assert_tests[:40],
            "heavy_mock_tests": sorted(heavy_mock_tests, key=lambda x: x["mock_references"], reverse=True),
            "network_calls_outside_mock": network_call_tests,
            "parse_errors": parse_errors,
        },
        "per_file": file_reports,
    }


def _module_name_for_path(py_file: Path) -> str:
    rel = py_file.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _extract_src_imports(py_file: Path, known_src_modules: Set[str]) -> Set[str]:
    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=py_file.as_posix())
    except (SyntaxError, UnicodeDecodeError):
        return set()

    cur_mod = _module_name_for_path(py_file)
    cur_pkg = cur_mod if py_file.name == "__init__.py" else cur_mod.rsplit(".", 1)[0] if "." in cur_mod else ""
    found: Set[str] = set()

    def _add_if_src(candidate: str) -> None:
        if candidate in known_src_modules:
            found.add(candidate)
            return
        # Handle `from src.foo.bar import baz` where baz is a submodule
        prefix = candidate
        while "." in prefix:
            prefix = prefix.rsplit(".", 1)[0]
            if prefix in known_src_modules:
                found.add(prefix)
                return

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("src."):
                    _add_if_src(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level > 0:
                pkg_parts = cur_pkg.split(".") if cur_pkg else []
                up = node.level - 1
                if up <= len(pkg_parts):
                    anchor = pkg_parts[: len(pkg_parts) - up]
                    resolved = ".".join(anchor + ([base] if base else []))
                    base = resolved
            if base.startswith("src."):
                _add_if_src(base)
                for alias in node.names:
                    cand = f"{base}.{alias.name}"
                    if cand in known_src_modules:
                        found.add(cand)
            elif base == "src":
                for alias in node.names:
                    cand = f"src.{alias.name}"
                    if cand in known_src_modules:
                        found.add(cand)
    return found


def _bfs_reachable(seeds: Set[str], adjacency: Dict[str, Set[str]]) -> Set[str]:
    visited: Set[str] = set()
    queue: deque[str] = deque(sorted(seeds))
    while queue:
        mod = queue.popleft()
        if mod in visited:
            continue
        visited.add(mod)
        for nxt in sorted(adjacency.get(mod, set())):
            if nxt not in visited:
                queue.append(nxt)
    return visited


def audit_src_modules() -> Dict[str, Any]:
    src_files = sorted(p for p in (ROOT / "src").rglob("*.py") if p.name != "__init__.py")
    src_modules: Dict[str, str] = {
        _module_name_for_path(p): p.relative_to(ROOT).as_posix() for p in src_files
    }
    known_src = set(src_modules.keys())

    # Build internal src -> src adjacency
    src_graph: Dict[str, Set[str]] = {}
    for p in src_files:
        mod = _module_name_for_path(p)
        src_graph[mod] = _extract_src_imports(p, known_src)

    def _direct_imports_in_paths(paths: List[Path]) -> Set[str]:
        mods: Set[str] = set()
        for p in paths:
            if p.exists() and p.is_file():
                mods |= _extract_src_imports(p, known_src)
        return mods

    api_entry_files = [
        ROOT / "api" / "main.py",
        ROOT / "api" / "shadow.py",
        ROOT / "api" / "reviewer_portal.py",
    ]
    api_all_files = sorted((ROOT / "api").rglob("*.py"))
    nexus_files = sorted((ROOT / "nexus").rglob("*.py"))
    eval_files = sorted((ROOT / "evaluation").rglob("*.py"))
    script_files = sorted((ROOT / "scripts").rglob("*.py"))
    other_runtime_files = sorted((ROOT / "monitoring").rglob("*.py")) + sorted((ROOT / "tools").rglob("*.py"))
    test_files = sorted((ROOT / "tests").rglob("*.py"))

    api_entry_direct = _direct_imports_in_paths(api_entry_files)
    api_all_direct = _direct_imports_in_paths(api_all_files)
    nexus_direct = _direct_imports_in_paths(nexus_files)
    eval_direct = _direct_imports_in_paths(eval_files)
    runtime_direct = api_all_direct | nexus_direct | eval_direct
    runtime_transitive = _bfs_reachable(runtime_direct, src_graph)

    api_entry_transitive = _bfs_reachable(api_entry_direct, src_graph)
    scripts_direct = _direct_imports_in_paths(script_files)
    scripts_transitive = _bfs_reachable(scripts_direct, src_graph)
    other_direct = _direct_imports_in_paths(other_runtime_files)
    other_transitive = _bfs_reachable(other_direct, src_graph)
    tests_direct = _direct_imports_in_paths(test_files)
    tests_transitive = _bfs_reachable(tests_direct, src_graph)

    non_runtime_non_script = known_src - runtime_transitive - scripts_transitive - other_transitive
    tests_only = sorted(non_runtime_non_script & tests_transitive)
    completely_unimported = sorted(non_runtime_non_script - tests_transitive)
    scripts_only = sorted((scripts_transitive | other_transitive) - runtime_transitive)
    runtime_reachable_not_api = sorted(runtime_transitive - api_entry_transitive)

    # Check if completely_unimported appear as string references anywhere (e.g. dynamic import/CLI/docs)
    text_mentions: Dict[str, List[str]] = {}
    search_files = api_all_files + nexus_files + eval_files + script_files + test_files
    for mod in completely_unimported:
        mentions: List[str] = []
        leaf = mod.rsplit(".", 1)[-1]
        for sf in search_files:
            try:
                content = sf.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if mod in content or leaf in content:
                mentions.append(sf.relative_to(ROOT).as_posix())
        if mentions:
            text_mentions[mod] = mentions[:10]

    return {
        "total_src_modules_excluding_init": len(known_src),
        "counts": {
            "api_entry_transitive": len(api_entry_transitive),
            "active_runtime_transitive_api_nexus_eval": len(runtime_transitive),
            "runtime_reachable_only_via_nexus_or_eval": len(runtime_reachable_not_api),
            "scripts_or_monitoring_only": len(scripts_only),
            "tests_only": len(tests_only),
            "completely_unimported": len(completely_unimported),
        },
        "api_entry_direct_imports": sorted(api_entry_direct),
        "api_entry_transitive_modules": sorted(api_entry_transitive),
        "active_runtime_modules": sorted(runtime_transitive),
        "runtime_via_nexus_or_eval_only": runtime_reachable_not_api,
        "scripts_or_monitoring_only_modules": scripts_only,
        "tests_only_modules": tests_only,
        "completely_unimported_modules": completely_unimported,
        "unimported_string_mentions": text_mentions,
        "module_paths": src_modules,
    }


def audit_dashboard_deps() -> Dict[str, Any]:
    pkg_path = ROOT / "dashboard" / "package.json"
    if not pkg_path.exists():
        return {"present": False}
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    deps = dict(pkg.get("dependencies", {}))
    dev_deps = dict(pkg.get("devDependencies", {}))

    code_files: List[Path] = []
    for ext in ("*.ts", "*.tsx", "*.js", "*.jsx", "*.mjs", "*.cjs", "*.css"):
        for p in (ROOT / "dashboard").rglob(ext):
            if "node_modules" in p.parts or ".next" in p.parts:
                continue
            code_files.append(p)

    # Include package.json scripts text for CLI devDependencies (eslint, tsx, typescript)
    scripts_text = " ".join(str(v) for v in pkg.get("scripts", {}).values())
    file_texts: Dict[str, str] = {
        p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8", errors="ignore")
        for p in code_files
    }

    import_pattern = re.compile(
        r"""(?:from\s+['"]([^'"]+)['"]|import\s+['"]([^'"]+)['"]|require\(\s*['"]([^'"]+)['"]\s*\))"""
    )

    imported_specs: Set[str] = set()
    spec_sources: Dict[str, List[str]] = {}
    for rel, text in file_texts.items():
        for m in import_pattern.finditer(text):
            spec = m.group(1) or m.group(2) or m.group(3)
            if not spec or spec.startswith("."):
                continue
            # Normalize package root (handle @scope/pkg/subpath -> @scope/pkg)
            parts = spec.split("/")
            pkg_root = "/".join(parts[:2]) if spec.startswith("@") and len(parts) >= 2 else parts[0]
            imported_specs.add(pkg_root)
            spec_sources.setdefault(pkg_root, [])
            if rel not in spec_sources[pkg_root]:
                spec_sources[pkg_root].append(rel)

    def _classify(dep_map: Dict[str, str], is_dev: bool) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        implicit_runtime = {"react-dom": "required peer runtime by next for DOM hydration"}
        implicit_dev = {
            "@types/node": "TypeScript ambient types",
            "@types/react": "TypeScript ambient types",
            "@types/react-dom": "TypeScript ambient types",
            "@typescript/native": "TypeScript preview toolchain package",
            "typescript": "tsc compiler invoked by typecheck script",
            "eslint": "CLI invoked by lint script",
            "tsx": "Node loader invoked by test script",
            "happy-dom": "DOM environment imported in tests/setup-env.mjs",
            "@testing-library/dom": "peer dependency of @testing-library/react",
        }
        for name, version in sorted(dep_map.items()):
            used_in = sorted(spec_sources.get(name, []))
            in_scripts = name in scripts_text
            note: Optional[str] = None
            if not used_in:
                if not is_dev and name in implicit_runtime:
                    note = implicit_runtime[name]
                elif is_dev and name in implicit_dev:
                    note = implicit_dev[name]
            results.append({
                "name": name,
                "version": version,
                "imported_in_source": bool(used_in),
                "files": used_in,
                "referenced_in_scripts": in_scripts,
                "note": note,
            })
        return results

    dep_results = _classify(deps, is_dev=False)
    dev_results = _classify(dev_deps, is_dev=True)
    return {
        "present": True,
        "scanned_files_count": len(file_texts),
        "dependencies": dep_results,
        "dev_dependencies": dev_results,
        "unimported_runtime_dependencies": [d["name"] for d in dep_results if not d["imported_in_source"]],
    }


def audit_readme_claims() -> Dict[str, Any]:
    targets = [ROOT / "README.md", ROOT / "docs" / "README.md"]
    matches: List[Dict[str, Any]] = []
    scanned: List[str] = []
    for target in targets:
        if not target.exists():
            continue
        rel = target.relative_to(ROOT).as_posix()
        scanned.append(rel)
        for lineno, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
            for label, pat in README_FLAG_PATTERNS:
                if pat.search(line):
                    matches.append({
                        "file": rel,
                        "line": lineno,
                        "term": label,
                        "snippet": line.strip()[:240],
                    })
    return {
        "scanned_files": scanned,
        "flagged_terms": [label for label, _ in README_FLAG_PATTERNS],
        "found_any": len(matches) > 0,
        "match_count": len(matches),
        "matches": matches,
    }


def main() -> None:
    TEST_AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    test_report = audit_tests()
    src_report = audit_src_modules()
    dashboard_report = audit_dashboard_deps()
    readme_report = audit_readme_claims()

    arch_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "src_module_usage": src_report,
        "dashboard_dependencies": dashboard_report,
        "readme_claim_audit": readme_report,
    }

    TEST_AUDIT_OUT.write_text(json.dumps(test_report, indent=2) + "\n", encoding="utf-8")
    ARCH_AUDIT_OUT.write_text(json.dumps(arch_report, indent=2) + "\n", encoding="utf-8")

    print(
        f"Test quality audit written to {TEST_AUDIT_OUT.relative_to(ROOT)} "
        f"(files={test_report['summary']['total_test_files']}, "
        f"funcs={test_report['summary']['total_test_functions']}, "
        f"empty={test_report['summary']['empty_test_count']}, "
        f"vacuous={test_report['summary']['vacuous_assert_test_count']}, "
        f"zero_any_assert={test_report['summary']['zero_any_assertion_test_count']}, "
        f"net_outside_mock={test_report['summary']['network_calls_outside_mock_test_count']})"
    )
    print(
        f"Architecture debt audit written to {ARCH_AUDIT_OUT.relative_to(ROOT)} "
        f"(src_total={src_report['total_src_modules_excluding_init']}, "
        f"runtime={src_report['counts']['active_runtime_transitive_api_nexus_eval']}, "
        f"scripts_only={src_report['counts']['scripts_or_monitoring_only']}, "
        f"tests_only={src_report['counts']['tests_only']}, "
        f"unimported={src_report['counts']['completely_unimported']}, "
        f"readme_flags={readme_report['match_count']})"
    )


if __name__ == "__main__":
    main()

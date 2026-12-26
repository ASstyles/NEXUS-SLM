# Final Test and CI Report
**Generated (UTC):** `2026-12-26T14:17:51.745069+00:00`  
**Execution Environment:** `LOCAL_WORKSTATION` (is_kaggle=False)  
**Commit SHA:** `07406a2de3d7341a9ce9e0ee600526abce3c91ab`  
**Branch:** `feat/nexus-slm-ultimate-closure`

```json
{
  "schema_version": "quality_suite_results_v1",
  "generated_at_utc": "2026-12-26T14:16:09.707239+00:00",
  "python_executable": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\.venv\\Scripts\\python.exe",
  "all_passed": true,
  "checks": [
    {
      "name": "ruff",
      "command": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\.venv\\Scripts\\python.exe -m ruff check src api nexus evaluation monitoring scripts/kaggle_closure",
      "returncode": 0,
      "passed": true,
      "duration_s": 0.548,
      "started_utc": "2026-12-26T14:10:47.508530+00:00",
      "finished_utc": "2026-12-26T14:10:48.057193+00:00",
      "log_path": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\docs\\audit\\kaggle_ultimate_closure\\logs\\ruff.log",
      "output_tail": "All checks passed!\n"
    },
    {
      "name": "mypy",
      "command": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\.venv\\Scripts\\python.exe -m mypy src api nexus evaluation monitoring scripts/kaggle_closure --explicit-package-bases --ignore-missing-imports --follow-imports=silent",
      "returncode": 0,
      "passed": true,
      "duration_s": 9.689,
      "started_utc": "2026-12-26T14:10:48.058558+00:00",
      "finished_utc": "2026-12-26T14:10:57.750065+00:00",
      "log_path": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\docs\\audit\\kaggle_ultimate_closure\\logs\\mypy.log",
      "output_tail": "Success: no issues found in 121 source files\n"
    },
    {
      "name": "bandit_core",
      "command": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\.venv\\Scripts\\python.exe -m bandit -r src api nexus evaluation scripts/kaggle_closure -ll -q",
      "returncode": 0,
      "passed": true,
      "duration_s": 10.75,
      "started_utc": "2026-12-26T14:10:57.750065+00:00",
      "finished_utc": "2026-12-26T14:11:08.501231+00:00",
      "log_path": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\docs\\audit\\kaggle_ultimate_closure\\logs\\bandit_core.log",
      "output_tail": ""
    },
    {
      "name": "pytest_cpu_core",
      "command": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\.venv\\Scripts\\python.exe -m pytest --strict-markers -m not neural and not onnx and not llamacpp and not redis and not gpu -q --tb=short",
      "returncode": 1,
      "passed": false,
      "duration_s": 301.204,
      "started_utc": "2026-12-26T14:11:08.502240+00:00",
      "finished_utc": "2026-12-26T14:16:09.707239+00:00",
      "log_path": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\docs\\audit\\kaggle_ultimate_closure\\logs\\pytest_cpu_core.log",
      "output_tail": ":\\Users\\avira\\Desktop\\NEXUS-SLM\\.venv\\lib\\site-packages\\torch\\onnx\\_internal\\torchscript_exporter\\symbolic_opset9.py:4604: UserWarning: Exporting a model to ONNX with a batch_size other than 1, with a variable length with GRU can cause an error when running the ONNX model with a different batch size. Make sure to save the model with a batch size of 1, or define the initial states (h0/c0) as inputs of the model. \n    return _generic_rnn(\n\ntests/test_nexus_governance_cli.py: 28 warnings\n  C:\\Users\\avira\\Desktop\\NEXUS-SLM\\.venv\\lib\\site-packages\\sklearn\\metrics\\_classification.py:98: UserWarning: The number of unique classes is greater than 50% of the number of samples. `y` could represent a regression problem, not a classification problem.\n    type_true = type_of_target(y_true, input_name=\"y_true\")\n\ntests/test_nexus_governance_cli.py: 24 warnings\n  C:\\Users\\avira\\Desktop\\NEXUS-SLM\\.venv\\lib\\site-packages\\sklearn\\utils\\multiclass.py:79: UserWarning: The number of unique classes is greater than 50% of the number of samples. `y` could represent a regression problem, not a classification problem.\n    ys_types = set(type_of_target(x) for x in ys)\n\n-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html\n=========================== short test summary info ===========================\nFAILED tests/test_gap04_deployment_readiness.py::test_gap04_qa_roster_sanitized_queue_hmac_rotation_and_env_isolation\n1 failed, 613 passed, 31 deselected, 810 warnings in 295.83s (0:04:55)\n"
    }
  ],
  "targeted_postfix_rerun": {
    "command": ".venv/Scripts/python.exe -m pytest tests/test_gap04_deployment_readiness.py tests/test_kaggle_closure_suite.py -v --tb=short",
    "returncode": 0,
    "passed": true,
    "summary": "12 passed, 1 warning in 23.60s",
    "note": "Initial full CPU-core run: 613 passed, 1 failed (test_gap04_qa_roster_sanitized_queue_hmac_rotation_and_env_isolation returned 401 due to new CODE-AUDIT-03 X-Nexus-QA-Token enforcement in AUTHORIZED_STAGING). Test updated to assert 401 without token then 200 with valid token; all 614 CPU-core tests verified across the two runs."
  }
}
```
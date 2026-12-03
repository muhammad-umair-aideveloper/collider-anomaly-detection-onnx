$ErrorActionPreference = "Stop"

Write-Host "Quality gate: ruff lint"
ruff check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Quality gate: pytest with timings"
pytest -q --durations=10
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Quality gate: number audit"
python scripts/audit_numbers.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Quality gate: link check"
python scripts/check_links.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "All quality gate checks passed."

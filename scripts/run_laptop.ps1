param(
  [string]$Role = "auto",
  [string]$Profile = "laptop-fast"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:YOLO_OFFLINE = "1"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
$env:PJ03_PROFILE = $Profile

& .\.venv\Scripts\python.exe -m orchestrator.run --role $Role

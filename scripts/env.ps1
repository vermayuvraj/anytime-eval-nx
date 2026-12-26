$repo = Split-Path -Path $PSScriptRoot -Parent
Set-Location -LiteralPath $repo
$env:TEMP=$env:TMP="$repo\.cache\tmp"
$env:UV_CACHE_DIR="$repo\.cache\uv"
$env:UV_PYTHON_INSTALL_DIR="$repo\.tools\python"
$env:UV_PYTHON_BIN_DIR="$repo\.tools\bin"
$env:UV_TOOL_DIR="$repo\.tools\uvtools"
$env:UV_NO_MODIFY_PATH='1'
$env:UV_LINK_MODE='copy'
$env:UV_SYSTEM_CERTS='true'
$env:HF_HOME="$repo\.cache\hf"
$env:HF_HUB_DISABLE_TELEMETRY='1'
$env:PIP_CACHE_DIR="$repo\.cache\pip"
$env:PYTHONUTF8='1'
$env:PYTHONNOUSERSITE='1'
$env:XDG_CACHE_HOME="$repo\.cache"
$env:MPLCONFIGDIR="$repo\.cache\mpl"
$env:TECTONIC_CACHE_DIR="$repo\.cache\tectonic"
$env:TECTONIC_CONFIG_DIR="$repo\.cache\tectonic"
$env:NUMBA_CACHE_DIR="$repo\.cache\numba"
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:POLARS_MAX_THREADS='6'
$env:NUMBA_NUM_THREADS='24'
if(Test-Path logs/hardware.json) { $env:NUMBA_NUM_THREADS=[string](Get-Content -Raw logs/hardware.json | ConvertFrom-Json).workers }
$env:PATH="$repo\.venv\Scripts;$repo\.tools;$env:PATH"

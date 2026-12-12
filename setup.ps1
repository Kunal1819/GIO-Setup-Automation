[CmdletBinding()]
param(
    [switch]$SkipModels,
    [switch]$RecreateVenv
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root

$Venv = Join-Path $Root ".venv"
$VenvPython = Join-Path $Venv "Scripts\python.exe"
$Cache = Join-Path $Root ".cache"
$ModelDir = Join-Path $Root ".ollama-models"
$Requirements = Join-Path $Root "requirements.txt"

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

Write-Step "Preparing folders and caches on D:"
New-Item -ItemType Directory -Force -Path $Cache | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Cache "pip") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Cache "tmp") | Out-Null
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Root "data\sources") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Root "data\style_samples") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Root "output") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Root "setup-logs") | Out-Null

$env:PIP_CACHE_DIR = Join-Path $Cache "pip"
$env:TMP = Join-Path $Cache "tmp"
$env:TEMP = Join-Path $Cache "tmp"
$env:ANONYMIZED_TELEMETRY = "False"
$env:CHROMA_TELEMETRY_ENABLED = "False"

Write-Step "Locating Python"
$PythonLauncher = $null
$PythonArgs = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.13 -c "import sys" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $PythonLauncher = "py"
        $PythonArgs = @("-3.13")
    }
}
if (-not $PythonLauncher) {
    $candidate = Get-Command python -ErrorAction SilentlyContinue
    if ($candidate) {
        $version = (& python -c "import sys; print(str(sys.version_info.major) + '.' + str(sys.version_info.minor))").Trim()
        if ($version -in @("3.11", "3.12", "3.13")) {
            $PythonLauncher = "python"
            $PythonArgs = @()
        }
    }
}
if (-not $PythonLauncher) {
    throw "Python 3.11-3.13 was not found. Install Python 3.13 and re-run setup.ps1."
}
Write-Host "Using $PythonLauncher $($PythonArgs -join ' ')"

if ($RecreateVenv -and (Test-Path -LiteralPath $Venv)) {
    Write-Step "Removing existing virtual environment"
    Remove-Item -LiteralPath $Venv -Recurse -Force
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Step "Creating virtual environment"
    & $PythonLauncher @PythonArgs -m venv $Venv
    if ($LASTEXITCODE -ne 0) {
        throw "Virtual environment creation failed."
    }
}

Write-Step "Installing pinned dependencies"
& $VenvPython -m pip install --upgrade pip wheel setuptools
if ($LASTEXITCODE -ne 0) {
    throw "pip bootstrap failed."
}
& $VenvPython -m pip install -r $Requirements
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed."
}

Write-Step "Verifying imports"
& $VenvPython -c "import langchain_ollama, langgraph, chromadb, ddgs, trafilatura, pymupdf, docx, rich, pydantic; print('imports ok')"
if ($LASTEXITCODE -ne 0) {
    throw "Import verification failed."
}

if ($SkipModels) {
    Write-Step "Skipping Ollama model checks (-SkipModels)"
    Write-Host "Setup complete. Commands:" -ForegroundColor Green
    Write-Host "  .\.venv\Scripts\python.exe main.py ingest"
    Write-Host "  .\.venv\Scripts\python.exe main.py write --topic `"...`" --thesis `"...; ...`" --words 1400"
    exit 0
}

Write-Step "Configuring Ollama model storage"
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", $ModelDir, "User")
$env:OLLAMA_MODELS = $ModelDir
Write-Host "OLLAMA_MODELS=$ModelDir"

$OllamaCommand = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $OllamaCommand) {
    Write-Warning "Ollama is not installed. Install it for free with: winget install Ollama.Ollama"
    Write-Warning "Then re-run: powershell -ExecutionPolicy Bypass -File .\setup.ps1"
    exit 1
}
$OllamaExe = $OllamaCommand.Source

function Test-OllamaApi {
    try {
        Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 3 | Out-Null
        return $true
    } catch {
        return $false
    }
}

if (-not (Test-OllamaApi)) {
    Write-Step "Starting Ollama server"
    Start-Process -FilePath $OllamaExe -ArgumentList "serve" -WindowStyle Hidden
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Seconds 1
        if (Test-OllamaApi) {
            $ready = $true
            break
        }
    }
    if (-not $ready) {
        throw "Ollama did not become reachable at http://localhost:11434."
    }
}
Write-Host "Ollama API is up."

$Installed = (& $OllamaExe list) 2>$null
foreach ($Model in @("qwen3:8b", "nomic-embed-text")) {
    $present = $false
    foreach ($line in $Installed) {
        if ($line -match [regex]::Escape($Model)) {
            $present = $true
            break
        }
    }
    if ($present) {
        Write-Host "Model already present: $Model"
    } else {
        Write-Step "Pulling $Model"
        & $OllamaExe pull $Model
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to pull $Model."
        }
    }
}

Write-Step "Setup complete"
Write-Host "Commands:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe main.py ingest"
Write-Host "  .\.venv\Scripts\python.exe main.py write --topic `"...`" --thesis `"...; ...`" --words 1400"
Write-Host "  .\.venv\Scripts\python.exe main.py"

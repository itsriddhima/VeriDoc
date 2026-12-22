param(
    [ValidateSet("all", "environment", "nli-smoke", "nli", "minilm", "deberta", "providers", "report", "tests")]
    [string]$Stage = "all",
    [string]$PythonPath = "python",
    [string]$DatasetPath,
    [string]$DatasetName,
    [string]$DatasetVersion,
    [int]$Threads = 0
)

$ErrorActionPreference = "Stop"
$repositoryRoot = $PSScriptRoot
$benchmarkRoot = Join-Path $repositoryRoot "benchmarks"
$resultsDirectory = Join-Path $benchmarkRoot "results"
$reportsDirectory = Join-Path $benchmarkRoot "reports"
$script:Failures = @()
$env:PYTHONDONTWRITEBYTECODE = "1"

if (-not (Get-Command $PythonPath -ErrorAction SilentlyContinue)) {
    Write-Error "Benchmark Python interpreter not found: $PythonPath"
    exit 2
}
if ($Threads -lt 0) {
    Write-Error "-Threads must be zero (configured default) or a positive integer."
    exit 2
}

function Invoke-BenchmarkCommand {
    param(
        [string]$Label,
        [string[]]$Arguments
    )

    Write-Host "`n=== $Label ==="
    $previousErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        $commandOutput = & $script:PythonPath @Arguments 2>&1
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    foreach ($line in $commandOutput) {
        if ($line -is [System.Management.Automation.ErrorRecord]) {
            Write-Host $line.Exception.Message
        } else {
            Write-Host $line
        }
    }
    if ($exitCode -ne 0) {
        $script:Failures += "$Label (exit code $exitCode)"
        Write-Warning "$Label failed; continuing independent stages where possible."
    }
    return $exitCode
}

function Invoke-EnvironmentValidation {
    $environmentPath = Join-Path $resultsDirectory "environment.json"
    $scriptPath = Join-Path $benchmarkRoot "scripts\validate_environment.py"
    $exitCode = Invoke-BenchmarkCommand `
        -Label "Benchmark environment diagnostics" `
        -Arguments @($scriptPath, "--output", $environmentPath)
    return $exitCode -eq 0
}

function Invoke-NliCandidate {
    param(
        [string]$Candidate,
        [string]$Mode
    )

    $nliDirectory = Join-Path $resultsDirectory "nli"
    New-Item -ItemType Directory -Force -Path $nliDirectory | Out-Null
    $suffix = if ($Mode -eq "smoke-only") { "-smoke" } else { "" }
    $outputPath = Join-Path $nliDirectory ($Candidate + $suffix + ".json")
    $scriptPath = Join-Path $benchmarkRoot "scripts\run_nli.py"
    $arguments = @(
        $scriptPath,
        "--candidate", $Candidate,
        "--mode", $Mode,
        "--output", $outputPath
    )
    if ($Threads -gt 0) {
        $arguments += @("--threads", "$Threads")
    }
    if ($DatasetPath) {
        $arguments += @("--dataset", $DatasetPath)
        if ($DatasetName) {
            $arguments += @("--dataset-name", $DatasetName)
        }
        if ($DatasetVersion) {
            $arguments += @("--dataset-version", $DatasetVersion)
        }
    }

    Invoke-BenchmarkCommand `
        -Label "$Candidate NLI $Mode" `
        -Arguments $arguments | Out-Null
}

function Invoke-ProviderStage {
    $outputPath = Join-Path $resultsDirectory "provider_results.json"
    $scriptPath = Join-Path $benchmarkRoot "scripts\run_providers.py"
    Invoke-BenchmarkCommand `
        -Label "Generation-provider checks" `
        -Arguments @($scriptPath, "--output", $outputPath) | Out-Null
}

function Invoke-ReportStage {
    $scriptPath = Join-Path $benchmarkRoot "scripts\generate_report.py"
    Invoke-BenchmarkCommand `
        -Label "Generate benchmark reports" `
        -Arguments @(
            $scriptPath,
            "--results-dir", $resultsDirectory,
            "--reports-dir", $reportsDirectory
        ) | Out-Null
}

$environmentRequired = $Stage -notin @("report")
$environmentIsValid = $true
if ($environmentRequired) {
    $environmentIsValid = Invoke-EnvironmentValidation
}

if (-not $environmentIsValid) {
    Write-Warning "Skipping requested stages because environment validation failed."
} else {
    switch ($Stage) {
        "all" {
            Invoke-NliCandidate -Candidate "minilm" -Mode "full"
            Invoke-NliCandidate -Candidate "deberta" -Mode "full"
            Invoke-ProviderStage
        }
        "environment" {
        }
        "nli-smoke" {
            Invoke-NliCandidate -Candidate "minilm" -Mode "smoke-only"
            Invoke-NliCandidate -Candidate "deberta" -Mode "smoke-only"
        }
        "nli" {
            Invoke-NliCandidate -Candidate "minilm" -Mode "full"
            Invoke-NliCandidate -Candidate "deberta" -Mode "full"
        }
        "minilm" {
            Invoke-NliCandidate -Candidate "minilm" -Mode "full"
        }
        "deberta" {
            Invoke-NliCandidate -Candidate "deberta" -Mode "full"
        }
        "providers" {
            Invoke-ProviderStage
        }
        "report" {
        }
        "tests" {
            Invoke-BenchmarkCommand `
                -Label "Benchmark unit tests" `
                -Arguments @(
                    "-m", "unittest", "discover",
                    "-s", (Join-Path $benchmarkRoot "tests"),
                    "-p", "test_*.py",
                    "-v"
                ) | Out-Null
        }
    }
}

if ($Stage -ne "tests") {
    Invoke-ReportStage
}

if ($script:Failures.Count -gt 0) {
    Write-Error ("Benchmark stages failed: " + ($script:Failures -join "; "))
    exit 1
}

Write-Host "`nBenchmark stage '$Stage' completed."
exit 0

param(
    [string]$ModelDirectory = "$PSScriptRoot/models/multilingual-e5-small",
    [switch]$KeywordOnly,
    [string]$Out = ""
)
$ErrorActionPreference = 'Stop'
$builder = Join-Path $PSScriptRoot 'tools/build.py'
if (!(Test-Path -LiteralPath $builder -PathType Leaf)) {
    throw "Missing build script: $builder"
}

$pyArgs = @('-B', $builder)
if ($KeywordOnly) {
    $pyArgs += '--keyword-only'
} elseif ($ModelDirectory) {
    $pyArgs += @('--model-dir', $ModelDirectory)
}
if ($Out) {
    $pyArgs += @('--out', $Out)
}

$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if ($pythonCmd) {
    & $pythonCmd.Source @pyArgs
} else {
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if (!$pyLauncher) {
        throw "Python 3.11+ is required to run tools/build.py."
    }
    & $pyLauncher.Source -3 @pyArgs
}
$code = $LASTEXITCODE
if ($code -ne 0) {
    throw "Ellie build failed (exit code $code)."
}

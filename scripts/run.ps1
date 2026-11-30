param(
    [ValidateSet('humans', 'animals', 'generic')]
    [string]$Domain = 'generic',
    [string]$InputCsv,
    [switch]$Demo
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $projectRoot 'src'
$arguments = @('-m', 'kinemakit', '--domain', $Domain)

if ($InputCsv) { $arguments += @('--input-csv', $InputCsv) }
if ($Demo) { $arguments += '--demo' }

Push-Location $projectRoot
try {
    python @arguments
}
finally {
    Pop-Location
}

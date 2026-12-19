[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$InputPath,
    [Parameter(Mandatory = $true)]
    [string]$OutputPath,
    [ValidateSet('CPU', 'DEBUG', 'CUDA')]
    [string]$Profile = 'CPU',
    [ValidateSet('none', 'f16', 'q8_0', 'q6_k', 'q4_k')]
    [string]$Quantize = 'none',
    [string]$Language = '',
    [string]$Name = '',
    [switch]$Overwrite
)

$ErrorActionPreference = 'Continue'
$configuration = if ($Profile -eq 'DEBUG') { 'Debug' } else { 'Release' }
$converter = Join-Path $PSScriptRoot (
    '..\.builds\' + $Profile.ToLowerInvariant() +
    '\bin\' + $configuration + '\pocket-tts-convert.exe')
$converter = [System.IO.Path]::GetFullPath($converter)

if (-not (Test-Path -LiteralPath $converter -PathType Leaf)) {
    [Console]::Error.WriteLine(
        "Converter executable not found. Run build.ps1 -Profile $Profile first.")
    exit 1
}

$cliArgs = @()
if ($Quantize -ne 'none') {
    $cliArgs += @('--quantize', $Quantize)
}
if (-not [string]::IsNullOrWhiteSpace($Language)) {
    $cliArgs += @('--language', $Language)
}
if (-not [string]::IsNullOrWhiteSpace($Name)) {
    $cliArgs += @('--name', $Name)
}
if ($Overwrite) {
    $cliArgs += '--overwrite'
}
$cliArgs += @($InputPath, $OutputPath)

& $converter @cliArgs
exit $LASTEXITCODE

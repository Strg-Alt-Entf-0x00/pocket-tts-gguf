[CmdletBinding()]
param(
    [ValidateSet('CPU', 'CPU-SHARED', 'CUDA', 'VULKAN', 'PORTABLE', 'NO-OPENMP')]
    [string]$Profile = 'CPU',
    [ValidateSet('Native', 'x64', 'ARM64')]
    [string]$Architecture = 'Native',
    [string]$Toolset = ''
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$baseProfile = $Profile.ToUpperInvariant()
$buildProfile = if ($Architecture -eq 'Native') { $baseProfile } else { "${baseProfile}-${Architecture}" }
if (-not [string]::IsNullOrWhiteSpace($Toolset)) {
    $safeToolset = ($Toolset.Trim() -replace '[^A-Za-z0-9_.-]', '_')
    $buildProfile = "${buildProfile}-${safeToolset}"
}

function Get-PackagePlatform {
    param([string]$RequestedArch)
    $arch = $RequestedArch.ToUpperInvariant()
    if ($arch -eq 'NATIVE') {
        try {
            $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToUpperInvariant()
        }
        catch {
            if ($env:PROCESSOR_ARCHITEW6432) {
                $arch = $env:PROCESSOR_ARCHITEW6432.ToUpperInvariant()
            }
            elseif ($env:PROCESSOR_ARCHITECTURE) {
                $arch = $env:PROCESSOR_ARCHITECTURE.ToUpperInvariant()
            }
            else {
                $arch = 'X64'
            }
        }
    }
    if ($arch -eq 'ARM64') {
        return 'windows-arm64'
    }
    return 'windows-x64'
}

function Get-PeMachineType {
    param([Parameter(Mandatory = $true)][string]$Path)

    $stream = [System.IO.File]::OpenRead($Path)
    $reader = $null
    try {
        $reader = New-Object System.IO.BinaryReader($stream)
        if ($stream.Length -lt 64 -or $reader.ReadUInt16() -ne 0x5A4D) {
            throw "Invalid PE executable header: $Path"
        }

        $stream.Position = 0x3c
        $peHeaderOffset = $reader.ReadUInt32()
        if ([long]$peHeaderOffset + 6 -gt $stream.Length) {
            throw "Invalid PE header offset: $Path"
        }

        $stream.Position = $peHeaderOffset
        if ($reader.ReadUInt32() -ne 0x00004550) {
            throw "Invalid PE signature: $Path"
        }
        return $reader.ReadUInt16()
    }
    finally {
        if ($reader) {
            $reader.Dispose()
        }
        else {
            $stream.Dispose()
        }
    }
}

$platform = Get-PackagePlatform -RequestedArch $Architecture
$expectedMachine = if ($platform -eq 'windows-arm64') { 0xAA64 } else { 0x8664 }
$configuration = 'Release'
$installDirectory = Join-Path (
    Join-Path (Join-Path $projectRoot '.dist') $buildProfile
) $configuration
$packageDirectory = Join-Path (Join-Path $projectRoot '.dist') 'packages'
$archiveProfileTag = $baseProfile.ToLowerInvariant()
if (-not [string]::IsNullOrWhiteSpace($Toolset)) {
    $archiveProfileTag = "$archiveProfileTag-$(($Toolset.Trim() -replace '[^A-Za-z0-9_.-]', '_').ToLowerInvariant())"
}
$archivePath = Join-Path $packageDirectory (
    "pocket-tts-gguf-0.1.0-$archiveProfileTag-$platform.zip")
$stagingDirectory = Join-Path $packageDirectory (
    "staging-$archiveProfileTag-$platform")

if (-not (Test-Path -LiteralPath $installDirectory -PathType Container)) {
    $hint = "build.ps1 -Profile $Profile"
    if ($Architecture -ne 'Native') { $hint += " -Architecture $Architecture" }
    if (-not [string]::IsNullOrWhiteSpace($Toolset)) { $hint += " -Toolset $($Toolset.Trim())" }
    throw "Missing install tree '$installDirectory'. Run $hint first."
}

$requiredFiles = @(
    (Join-Path $installDirectory 'bin\pocket-tts-generate.exe'),
    (Join-Path $installDirectory 'bin\pocket-tts-convert.exe'),
    (Join-Path $installDirectory 'include\pocket_tts\engine.hpp'),
    (Join-Path $installDirectory 'include\pocket_tts\converter.hpp'),
    (Join-Path $installDirectory 'include\pocket_tts\pocket_tts_c.h'),
    (Join-Path $installDirectory 'share\licenses\pocket-tts-gguf\LICENSE'),
    (Join-Path $installDirectory 'share\licenses\pocket-tts-gguf\THIRD_PARTY_NOTICES.md')
)
if ($baseProfile -eq 'CPU-SHARED') {
    $requiredFiles += (Join-Path $installDirectory 'bin\pocket-tts-core.dll')
}
foreach ($requiredFile in $requiredFiles) {
    if (-not (Test-Path -LiteralPath $requiredFile -PathType Leaf)) {
        throw "Missing release file: $requiredFile"
    }
}

$binaryDirectory = Join-Path $installDirectory 'bin'
$releaseBinaries = @(
    Get-ChildItem -LiteralPath $binaryDirectory -Recurse -File |
        Where-Object { $_.Extension -in @('.exe', '.dll') }
)
if ($releaseBinaries.Count -eq 0) {
    throw "No Windows executables or DLLs found in '$binaryDirectory'."
}
foreach ($binary in $releaseBinaries) {
    $actualMachine = Get-PeMachineType -Path $binary.FullName
    if ($actualMachine -ne $expectedMachine) {
        throw ("Architecture mismatch in '{0}': expected PE machine 0x{1:X4} for {2}, found 0x{3:X4}." -f
            $binary.FullName, $expectedMachine, $platform, $actualMachine)
    }
}

New-Item -ItemType Directory -Path $packageDirectory -Force | Out-Null
if (Test-Path -LiteralPath $stagingDirectory) {
    Remove-Item -LiteralPath $stagingDirectory -Recurse -Force
}
if (Test-Path -LiteralPath $archivePath) {
    Remove-Item -LiteralPath $archivePath -Force
}
New-Item -ItemType Directory -Path $stagingDirectory -Force | Out-Null
Copy-Item -LiteralPath $installDirectory -Destination $stagingDirectory -Recurse
$payloadDirectory = Join-Path $stagingDirectory (Split-Path $installDirectory -Leaf)

$files = Get-ChildItem -LiteralPath $payloadDirectory -Recurse -File |
    Sort-Object FullName
$entries = foreach ($file in $files) {
    $relativePath = $file.FullName.Substring(
        $payloadDirectory.Length).TrimStart([char[]]@('\', '/'))
    [PSCustomObject]@{
        path = $relativePath.Replace('\', '/')
        sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        bytes = $file.Length
    }
}

$commit = (& git -C $projectRoot rev-parse HEAD 2>$null)
if ($LASTEXITCODE -ne 0) {
    $commit = $null
}
$manifest = [ordered]@{
    format_version = 1
    product = 'pocket-tts-gguf'
    version = '0.1.0'
    profile = $buildProfile
    configuration = $configuration
    platform = $platform
    generated_at = [DateTimeOffset]::Now.ToString('yyyy-MM-ddTHH:mm:sszzz')
    source_commit = $commit
    files = @($entries)
}
$manifestPath = Join-Path $payloadDirectory 'RELEASE_MANIFEST.json'
$manifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $manifestPath -Encoding UTF8

Compress-Archive -LiteralPath $payloadDirectory -DestinationPath $archivePath
Remove-Item -LiteralPath $stagingDirectory -Recurse -Force

Write-Host "Release package created: $archivePath"
Write-Host "SHA-256: $((Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant())"

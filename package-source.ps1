[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$packageDirectory = Join-Path (Join-Path $projectRoot '.dist') 'packages'
$archivePath = Join-Path $packageDirectory 'pocket-tts-gguf-0.1.0-source.zip'
$stagingDirectory = Join-Path $packageDirectory 'staging-source'
$payloadDirectory = Join-Path $stagingDirectory 'pocket-tts-gguf-0.1.0'

New-Item -ItemType Directory -Path $packageDirectory -Force | Out-Null
if (Test-Path -LiteralPath $stagingDirectory) {
    Remove-Item -LiteralPath $stagingDirectory -Recurse -Force
}
if (Test-Path -LiteralPath $archivePath) {
    Remove-Item -LiteralPath $archivePath -Force
}
New-Item -ItemType Directory -Path $payloadDirectory -Force | Out-Null

$publicItems = @(
    'CMakeLists.txt',
    'CHANGELOG.md',
    'LICENSE',
    'README.md',
    'THIRD_PARTY_NOTICES.md',
    '.gitattributes',
    '.gitignore',
    'build.ps1',
    'package-release.ps1',
    'package-source.ps1',
    '.github',
    'cmake',
    'include',
    'src',
    'tests',
    'tools'
)
foreach ($item in $publicItems) {
    Copy-Item -LiteralPath (Join-Path $projectRoot $item) `
        -Destination $payloadDirectory -Recurse
}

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
    artifact = 'source'
    generated_at = [DateTimeOffset]::Now.ToString('yyyy-MM-ddTHH:mm:sszzz')
    source_commit = $commit
    files = @($entries)
}
$manifestPath = Join-Path $payloadDirectory 'RELEASE_MANIFEST.json'
$manifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $manifestPath -Encoding UTF8

Compress-Archive -LiteralPath $payloadDirectory -DestinationPath $archivePath
Remove-Item -LiteralPath $stagingDirectory -Recurse -Force

Write-Host "Source package created: $archivePath"
Write-Host "SHA-256: $((Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant())"

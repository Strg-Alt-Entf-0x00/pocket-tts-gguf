$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$manifestPath = Join-Path $PSScriptRoot 'reference-sources.json'
$destinationRoot = Join-Path $projectRoot '.builds\benchmark-deps\references'

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw 'Git is required to fetch the benchmark reference source.'
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($manifest.schema_version -ne 1 -or $manifest.sources.Count -ne 1) {
    throw "Unsupported benchmark reference manifest: $manifestPath"
}
New-Item -ItemType Directory -Path $destinationRoot -Force | Out-Null

foreach ($source in $manifest.sources) {
    if ($source.commit -notmatch '^[0-9a-f]{40}$') {
        throw "Invalid pinned commit for '$($source.name)'."
    }

    $targetPath = Join-Path $destinationRoot $source.directory
    if (Test-Path -LiteralPath $targetPath) {
        $actualCommit = (& git -C $targetPath rev-parse HEAD 2>$null)
        if ($LASTEXITCODE -ne 0) {
            throw "Reference destination exists but is not a Git checkout: $targetPath"
        }
        if ($actualCommit.Trim() -ne $source.commit) {
            throw "Existing reference is not at the pinned commit. Move it aside before fetching again: $targetPath"
        }
        $actualRemote = (& git -C $targetPath remote get-url origin 2>$null)
        if ($LASTEXITCODE -ne 0 -or $actualRemote.Trim() -ne $source.repository) {
            throw "Existing reference has an unexpected Git remote: $targetPath"
        }
        $workingTree = (& git -C $targetPath status --porcelain --untracked-files=all)
        if ($LASTEXITCODE -ne 0 -or -not [string]::IsNullOrWhiteSpace(($workingTree -join ''))) {
            throw "Existing benchmark reference is not a clean checkout: $targetPath"
        }
        Write-Output "Already present at pinned commit: $($source.name) ($($source.commit))"
        continue
    }

    $temporaryPath = Join-Path $destinationRoot (
        ".$($source.directory).$([Guid]::NewGuid().ToString('N')).tmp"
    )
    try {
        Write-Output "Fetching $($source.name) at $($source.commit)..."
        & git clone --filter=blob:none --no-checkout --no-tags `
            --single-branch --branch $source.branch `
            $source.repository $temporaryPath
        if ($LASTEXITCODE -ne 0) {
            throw "Git clone failed for benchmark reference '$($source.name)'."
        }
        & git -C $temporaryPath fetch --depth 1 origin $source.commit
        if ($LASTEXITCODE -ne 0) {
            throw "Could not fetch pinned commit $($source.commit)."
        }
        & git -C $temporaryPath checkout --detach $source.commit
        if ($LASTEXITCODE -ne 0) {
            throw "Could not check out pinned commit $($source.commit)."
        }
        $actualCommit = (& git -C $temporaryPath rev-parse HEAD).Trim()
        if ($LASTEXITCODE -ne 0 -or $actualCommit -ne $source.commit) {
            throw 'Fetched reference does not match the pinned commit.'
        }
        Move-Item -LiteralPath $temporaryPath -Destination $targetPath
        Write-Output "Ready: $targetPath"
    } finally {
        if (Test-Path -LiteralPath $temporaryPath) {
            Remove-Item -LiteralPath $temporaryPath -Recurse -Force
        }
    }
}

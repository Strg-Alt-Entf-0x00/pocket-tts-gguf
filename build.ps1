[CmdletBinding()]
param(
    [ValidateSet('CPU', 'CPU-SHARED', 'CUDA', 'VULKAN', 'DEBUG', 'NO-OPENMP', 'PORTABLE')]
    [string]$Profile = 'CPU',
    [ValidateSet('Native', 'x64', 'ARM64')]
    [string]$Architecture = 'Native',
    [string]$Toolset = '',
    [string]$TestSafetensorsPath = '',
    [string]$TestTokenizerPath = '',
    [string]$TestVoicePath = ''
)

$ErrorActionPreference = 'Continue'
$repoRoot = $PSScriptRoot
$Profile = $Profile.ToUpperInvariant()
$logDirectory = Join-Path $repoRoot '.logs'
$configuration = if ($Profile -eq 'DEBUG') { 'Debug' } else { 'Release' }
$buildProfile = if ($Architecture -eq 'Native') { $Profile } else { "${Profile}-${Architecture}" }
if (-not [string]::IsNullOrWhiteSpace($Toolset)) {
    $safeToolset = ($Toolset.Trim() -replace '[^A-Za-z0-9_.-]', '_')
    $buildProfile = "${buildProfile}-${safeToolset}"
}
$buildDirectory = Join-Path (Join-Path $repoRoot '.builds') (Join-Path $buildProfile $configuration)
$started = [DateTimeOffset]::Now
$timestamp = $started.ToString('yyyy-MM-dd_HH-mm-ss')
$logPath = Join-Path $logDirectory "${timestamp}_build_${buildProfile}.log"
$suffix = 1

try {
    $null = New-Item -ItemType Directory -Path $logDirectory -Force
    while (Test-Path -LiteralPath $logPath) {
        $logPath = Join-Path $logDirectory ('{0}_build_{1}_{2:D2}.log' -f
            $timestamp, $buildProfile, $suffix)
        $suffix++
    }
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $script:LogWriter = New-Object System.IO.StreamWriter($logPath, $false, $utf8)
}
catch {
    [Console]::Error.WriteLine("Could not initialize build log: $($_.Exception.Message)")
    exit 1
}
$script:LogWriter.AutoFlush = $true

function Get-HostArchitecture {
    try {
        return [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToUpperInvariant()
    }
    catch {
        if ($env:PROCESSOR_ARCHITEW6432) {
            return $env:PROCESSOR_ARCHITEW6432.ToUpperInvariant()
        }
        if ($env:PROCESSOR_ARCHITECTURE) {
            return $env:PROCESSOR_ARCHITECTURE.ToUpperInvariant()
        }
        return 'X64'
    }
}

function Write-BuildLog {
    param([string]$Level, [string]$Stage, [string]$Message)
    $now = [DateTimeOffset]::Now
    $line = '[{0}] [{1}] [{2}] [{3}] {4}' -f `
        $now.ToString('yyyy-MM-dd'), $now.ToString('HH:mm:ss.fffzzz'),
        $Level.PadRight(5), $Stage, $Message
    $script:LogWriter.WriteLine($line)
    [Console]::WriteLine($Message)
}

function Repair-StaleCMakeCache {
    param([string[]]$Arguments)

    $buildPath = $null
    $sourcePath = $PSScriptRoot
    for ($index = 0; $index -lt ($Arguments.Count - 1); $index++) {
        if ($Arguments[$index] -ieq '-B') { $buildPath = $Arguments[$index + 1] }
        elseif ($Arguments[$index] -ieq '-S') { $sourcePath = $Arguments[$index + 1] }
    }
    if (-not $buildPath) { return }

    $buildPath = [IO.Path]::GetFullPath($buildPath).TrimEnd([char[]]@('\', '/'))
    $sourcePath = [IO.Path]::GetFullPath($sourcePath).TrimEnd([char[]]@('\', '/'))
    $projectPath = [IO.Path]::GetFullPath($PSScriptRoot).TrimEnd([char[]]@('\', '/'))
    if (-not $buildPath.StartsWith($projectPath + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to repair CMake cache outside the project: $buildPath"
    }

    $cachePath = Join-Path $buildPath 'CMakeCache.txt'
    if (-not (Test-Path -LiteralPath $cachePath -PathType Leaf)) { return }
    $cache = Get-Content -LiteralPath $cachePath
    $sourceEntry = $cache | Where-Object { $_ -match '^CMAKE_HOME_DIRECTORY:INTERNAL=' } | Select-Object -First 1
    $buildEntry = $cache | Where-Object { $_ -match '^CMAKE_CACHEFILE_DIR:INTERNAL=' } | Select-Object -First 1
    $cachedSource = if ($sourceEntry) { $sourceEntry -replace '^CMAKE_HOME_DIRECTORY:INTERNAL=', '' } else { '' }
    $cachedBuild = if ($buildEntry) { $buildEntry -replace '^CMAKE_CACHEFILE_DIR:INTERNAL=', '' } else { '' }
    if (($cachedSource -and ([IO.Path]::GetFullPath($cachedSource).TrimEnd([char[]]@('\', '/')) -cne $sourcePath)) -or
        ($cachedBuild -and ([IO.Path]::GetFullPath($cachedBuild).TrimEnd([char[]]@('\', '/')) -cne $buildPath))) {
        Write-BuildLog -Level 'WARN' -Stage 'cmake' `
            -Message "Stale CMake cache detected; recreating generated build directory '$buildPath'."
        Remove-Item -LiteralPath $buildPath -Recurse -Force
    }
}

function Invoke-LoggedCommand {
    param([string]$Executable, [string]$Stage, [string[]]$Arguments)
    if ([IO.Path]::GetFileNameWithoutExtension($Executable) -ieq 'cmake' -and $Arguments -contains '-B') {
        Repair-StaleCMakeCache -Arguments $Arguments
    }
    Write-BuildLog -Level 'INFO' -Stage $Stage `
        -Message ($Executable + ' ' + ($Arguments -join ' '))
    & $Executable @Arguments 2>&1 | ForEach-Object {
        $line = $_.ToString()
        $level = 'INFO'
        if ($line -match '(?i)(fatal error|cmake error|error [A-Z]+\d+|errors while running ctest|^\s*The following tests FAILED:)') {
            $level = 'ERROR'
        }
        elseif ($line -match '(?i)(warning [A-Z]+\d+|cmake warning)') {
            $level = 'WARN'
        }
        Write-BuildLog -Level $level -Stage $Stage -Message $line
    }
    $commandExitCode = $LASTEXITCODE
    if ($commandExitCode -ne 0) {
        throw "$Executable failed during $Stage with exit code $commandExitCode."
    }
}

$exitCode = 0
$stage = 'build'
$hostArch = Get-HostArchitecture
$effectiveArch = if ($Architecture -eq 'Native') { $hostArch } else { $Architecture.ToUpperInvariant() }
$toolsetSummary = if ([string]::IsNullOrWhiteSpace($Toolset)) { 'default' } else { $Toolset.Trim() }
Write-BuildLog -Level 'START' -Stage 'build' `
    -Message "Pocket TTS GGUF; profile=$Profile; architecture=$Architecture (effective=$effectiveArch); toolset=$toolsetSummary; configuration=$configuration"
try {
    $stage = 'configure'
    if ($Profile -eq 'PORTABLE' -and $effectiveArch -eq 'ARM64' -and ($Toolset -notmatch '(?i)clang')) {
        throw "GGML v1.3.0 with MSVC on ARM64 requires GGML_NATIVE=ON. Use '-Profile CPU -Architecture ARM64' on MSVC, or pass '-Toolset ClangCL' for PORTABLE ARM64 builds."
    }
    $configureArguments = @(
        '-S', $repoRoot,
        '-B', $buildDirectory,
        "-DCMAKE_INSTALL_PREFIX=$(Join-Path (Join-Path $repoRoot '.dist') (Join-Path $buildProfile $configuration))",
        '-DPOCKET_TTS_BUILD_TESTS=ON',
        '-DPOCKET_TTS_BUILD_MANUAL_WORKBENCH=OFF',
        '-DPOCKET_TTS_FETCH_DEPENDENCIES=ON'
    )
    $testAssetPaths = @(
        $TestSafetensorsPath,
        $TestTokenizerPath,
        $TestVoicePath
    )
    $resolvedTestAssetPaths = @()
    $providedTestAssetCount = 0
    foreach ($testAssetPath in $testAssetPaths) {
        if (-not [string]::IsNullOrWhiteSpace($testAssetPath)) {
            $providedTestAssetCount++
            $resolvedTestAssetPath = [System.IO.Path]::GetFullPath($testAssetPath)
            if (-not (Test-Path -LiteralPath $resolvedTestAssetPath -PathType Leaf)) {
                throw "Test asset file does not exist: $testAssetPath"
            }
            $resolvedTestAssetPaths += $resolvedTestAssetPath
        } else {
            $resolvedTestAssetPaths += ''
        }
    }
    if ($providedTestAssetCount -ne 0 -and $providedTestAssetCount -ne 3) {
        throw 'Pass all three test asset paths together, or leave all three empty.'
    }
    $configureArguments += @(
        "-DPOCKET_TTS_TEST_SAFETENSORS=$($resolvedTestAssetPaths[0])",
        "-DPOCKET_TTS_TEST_TOKENIZER=$($resolvedTestAssetPaths[1])",
        "-DPOCKET_TTS_TEST_VOICE=$($resolvedTestAssetPaths[2])"
    )
    if ($Architecture -ne 'Native') {
        $configureArguments += @('-A', $Architecture)
    }
    if (-not [string]::IsNullOrWhiteSpace($Toolset)) {
        $configureArguments += @('-T', $Toolset.Trim())
    }
    if ($Profile -eq 'NO-OPENMP') {
        $configureArguments += '-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=TRUE'
    }
    if ($Profile -eq 'PORTABLE') {
        $configureArguments += '-DPOCKET_TTS_GGML_HOST_OPTIMIZATION=OFF'
    }
    if ($Profile -eq 'CUDA') {
        $configureArguments += '-DPOCKET_TTS_GGML_CUDA=ON'
    }
    if ($Profile -eq 'CPU-SHARED') {
        $configureArguments += '-DPOCKET_TTS_BUILD_SHARED=ON'
    }
    if ($Profile -eq 'VULKAN') {
        $configureArguments += '-DPOCKET_TTS_GGML_VULKAN=ON'
    }
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'configure' `
        -Arguments $configureArguments

    $stage = 'compile'
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'compile' -Arguments @(
        '--build', $buildDirectory,
        '--config', $configuration,
        '--parallel'
    )

    $stage = 'test'
    Invoke-LoggedCommand -Executable 'ctest' -Stage 'test' -Arguments @(
        '--test-dir', $buildDirectory,
        '-C', $configuration,
        '--output-on-failure'
    )

    $stage = 'install'
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'install' -Arguments @(
        '--install', $buildDirectory,
        '--config', $configuration
    )
}
catch {
    $exitCode = 1
    Write-BuildLog -Level 'ERROR' -Stage $stage -Message $_.Exception.Message
}
finally {
    $stopped = [DateTimeOffset]::Now
    $elapsed = $stopped - $started
    $result = if ($exitCode -eq 0) { 'SUCCESS' } else { 'FAILED' }
    Write-BuildLog -Level $result -Stage 'build' -Message (
        'Build finished [Duration: {0:00}:{1:00}:{2:00}.{3:000}] [exit={4}]' -f
        [math]::Floor($elapsed.TotalHours), $elapsed.Minutes,
        $elapsed.Seconds, $elapsed.Milliseconds, $exitCode)
    $script:LogWriter.Dispose()
}

Write-Host "Build log saved to: $logPath"
exit $exitCode

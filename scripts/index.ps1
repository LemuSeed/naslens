# Build the index (read-only scan of the media library).
#
#   powershell -File scripts\index.ps1 -Stage scan
#   powershell -File scripts\index.ps1 -Stage all       # scan -> meta -> embed -> video
#   powershell -File scripts\index.ps1 -Stage daily     # for a scheduled task
#
# Stage order is a hard constraint: meta MUST run before embed/video, otherwise the
# records get status='done' and meta will never pick them up again (EXIF would be lost).
param(
    [ValidateSet('status', 'scan', 'meta', 'embed', 'video', 'ocr', 'all', 'daily')]
    [string]$Stage = 'status',
    [string]$Root = '',
    [int]$Limit = 0,
    [string]$Python = '',
    [string]$LogDir = '',
    [switch]$DryRun,
    [switch]$Quiet
)

$ErrorActionPreference = 'Stop'
try { [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false) } catch {}

$repo = Split-Path -Parent $PSScriptRoot

# --- python ---------------------------------------------------------------
if (-not $Python) { $Python = $env:NASLENS_PYTHON }
if (-not $Python) {
    if ($env:CONDA_PREFIX) { $c = Join-Path $env:CONDA_PREFIX 'python.exe'; if (Test-Path $c) { $Python = $c } }
}
if (-not $Python) {
    foreach ($cand in @('py', 'python3', 'python')) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source) { $Python = $cmd.Source; break }
    }
}
if (-not $Python -or -not (Test-Path $Python)) {
    if (-not $Python) { $Python = 'python' } else {
        throw "找不到 Python：$Python。用 -Python 或 NASLENS_PYTHON 指定解释器路径。"
    }
}

# --- index dir / logs -----------------------------------------------------
if (-not $env:NASLENS_INDEX_DIR -and -not $env:PVS_INDEX_DIR) {
    $env:NASLENS_INDEX_DIR = Join-Path $env:USERPROFILE 'naslens-index'
}
if (-not $LogDir) { $idxForLog = $env:NASLENS_INDEX_DIR; if (-not $idxForLog) { $idxForLog = $env:PVS_INDEX_DIR }; $LogDir = Join-Path $idxForLog 'logs' }
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$log = Join-Path $LogDir ("naslens-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + ".log")

function Say([string]$msg, [string]$tag = 'INFO') {
    $line = "[$tag] $msg"
    Add-Content -LiteralPath $log -Value $line -Encoding utf8
    if (-not $Quiet) { Write-Host $line }
}

function Invoke-Stage([string]$name) {
    $map = @{
        scan  = @('scanner')
        meta  = @('meta')
        embed = @('embed')
        video = @('video')
        ocr   = @('ocr', '--index')
        status = @('stats')
    }
    $argv = @($map[$name])
    if ($Root -and ($name -in @('scan', 'meta', 'ocr', 'video'))) { $argv += @('--root', $Root) }
    if ($Limit -gt 0 -and $name -in @('meta', 'embed', 'video', 'ocr')) { $argv += @('--limit', "$Limit") }
    if ($DryRun) {
        if ($name -eq 'scan') { $argv += '--dry-run' }
        elseif ($name -eq 'ocr') { $argv = @('ocr', '--find', '__dryrun__') }
    }

    $mod = $argv[0]
    $rest = @()
    if ($argv.Length -gt 1) { $rest = $argv[1..($argv.Length - 1)] }

    $t0 = Get-Date
    Say "RUN  $name -> naslens.$mod $($rest -join ' ')"
    $psi = @{ FilePath = $Python; ArgumentList = (@('-m', "naslens.$mod") + $rest); NoNewWindow = $true }
    Push-Location $repo
    try { $code = (Start-Process @psi -Wait -PassThru).ExitCode } finally { Pop-Location }
    $secs = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    if ($code -eq 0) { Say "OK   $name ($secs s)" } else { Say "FAIL $name (rc=$code, $secs s)" 'ERROR' }
    return $code
}

$stages = switch ($Stage) {
    'status' { @('status') }
    'all'    { @('scan', 'meta', 'embed', 'video') }
    'daily'  { @('scan', 'meta', 'embed', 'video') }
    default  { @($Stage) }
}

Say "naslens index | stage=$Stage | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Say "python = $Python"
$idxShown = $env:NASLENS_INDEX_DIR; if (-not $idxShown) { $idxShown = $env:PVS_INDEX_DIR }; Say "index  = $idxShown"
if ($Root) { Say "root   = $Root" }
Say "plan   = $($stages -join ' -> ')"

$failed = @()
foreach ($s in $stages) {
    $rc = Invoke-Stage $s
    if ($rc -ne 0) {
        $failed += $s
        if ($s -eq 'scan') { Say 'scan 失败 -> 中止后续阶段' 'ERROR'; break }
    }
}

if ($failed.Count -eq 0) {
    Say "SUMMARY result=ok | $($stages -join ',')"
    exit 0
}
Say "SUMMARY result=degraded | failed=$($failed -join ',')" 'ERROR'
exit 1

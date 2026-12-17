# Run from PowerShell in a fresh process so that environment changes stay local.
[CmdletBinding()]
param(
    [ValidateSet('Verify', 'Calibration', 'Development', 'Probe', 'All')]
    [string]$Mode = 'Verify',
    [string]$Scratch,
    [string]$Python = 'D:\Anaconda\python.exe',
    [string]$OutputDirectory,
    [ValidateSet('Converted','Timing','Motion','Joint','Light','HalfMotion')]
    [string]$ListenArm = 'HalfMotion',
    [int]$Threads = 6
)
$ErrorActionPreference = 'Stop'
$repo = (Get-Item -LiteralPath $PSScriptRoot).Parent.Parent.Parent.FullName
$workspace = Split-Path -Parent $repo
$cache = Join-Path $workspace '.cache'
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $cache 'cyber_r3' }
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
if ($Scratch) { $Scratch = (Resolve-Path -LiteralPath $Scratch).Path }
$basePaths = @($repo, (Join-Path $repo 'legacy'), $workspace)
$judgePaths = @($basePaths) + @((Join-Path $workspace '.venvs\pybot-eval-site'))
$scorePaths = @($basePaths) + @(
    (Join-Path $workspace '.venvs\pybot-ruler-site'),
    (Join-Path $workspace '.venvs\pybot-eval-site'),
    (Join-Path $workspace '.venvs\pybot-tools-site')
)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '2026'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:KMP_BLOCKTIME = '0'
$env:OMP_WAIT_POLICY = 'PASSIVE'
$env:HF_HOME = Join-Path $cache 'hf'
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TORCH_HOME = Join-Path $cache 'torch'
$env:NUMBA_CACHE_DIR = Join-Path $OutputDirectory 'numba_cache'
$env:PYBOT_WHISPER_DEVICE = 'cuda'
$sets = @('dev10','fresh12','conversation16')
$manifests = foreach ($set in $sets) {
    foreach ($prefix in 'stages','trial','followup','half') { "$($prefix)_$set.json" }
}

function Invoke-CyberR3Module {
    param([string[]]$Paths, [string]$Module, [string[]]$ModuleArgs = @())
    $env:PYTHONPATH = $Paths -join [IO.Path]::PathSeparator
    & $Python -B -u -m "tools.naturalness.cyber_r3.$Module" --out $OutputDirectory @ModuleArgs
    if ($LASTEXITCODE -ne 0) { throw "R3 step failed in $Module ($LASTEXITCODE)" }
}

Push-Location -LiteralPath $repo
try {
    if ($Mode -in 'Calibration','All') {
        if (-not (Test-Path -LiteralPath (Join-Path $OutputDirectory 'anchors_manifest.json'))) {
            if (-not $Scratch) { throw 'Specify the existing R3 scratch folder with -Scratch.' }
            Invoke-CyberR3Module $basePaths anchors @('--scratch', $Scratch)
        }
        foreach ($stage in 'physics','w2v','whisper','mos') {
            Invoke-CyberR3Module $scorePaths collect @($stage, '--threads', "$Threads")
        }
        Invoke-CyberR3Module $judgePaths checks
        Invoke-CyberR3Module $basePaths distribution
    }
    Invoke-CyberR3Module $basePaths analyse
    if ($Mode -eq 'Calibration') { return }
    if ($Mode -in 'Development','All') {
        if (-not (Test-Path -LiteralPath (Join-Path $OutputDirectory 'replication.json'))) {
            if (-not $Scratch) { throw 'Specify the archived development audio with -Scratch.' }
            Invoke-CyberR3Module $judgePaths replicate @('freeze','--scratch',$Scratch)
        }
        Invoke-CyberR3Module $basePaths stages
        Invoke-CyberR3Module $basePaths trial (@('--sets') + $sets)
        Invoke-CyberR3Module $basePaths trial (@('--followup','--sets') + $sets)
        Invoke-CyberR3Module $basePaths trial (@('--half-motion','--sets') + $sets)
        $inputs = @('--manifests','replication.json') + $manifests
        Invoke-CyberR3Module $judgePaths replicate (@('checks') + $inputs)
        Invoke-CyberR3Module $scorePaths replicate (@('w2v','--threads',"$Threads") + $inputs)
        Invoke-CyberR3Module $scorePaths replicate (@('quality','--threads',"$Threads") + $inputs)
        Invoke-CyberR3Module $basePaths replicate (@('distances','--manifests') + $manifests)
        Invoke-CyberR3Module $basePaths robustness
        Invoke-CyberR3Module $judgePaths ballot @('--arm',$ListenArm,'--output',(Join-Path $OutputDirectory 'listen.html'))
    }
    Invoke-CyberR3Module $basePaths evidence
    if ($Mode -in 'Probe','All') {
        Invoke-CyberR3Module $basePaths probe @('render')
        Invoke-CyberR3Module $judgePaths probe @('checks')
        Invoke-CyberR3Module $scorePaths probe @('w2v')
        Invoke-CyberR3Module $scorePaths probe @('quality')
        Invoke-CyberR3Module $basePaths probe @('source')
        Invoke-CyberR3Module $judgePaths probe @('source-checks')
    }
    if (($Mode -in 'Probe','All') -or (($Mode -eq 'Verify') -and (Test-Path -LiteralPath (Join-Path $OutputDirectory 'new24_summary.json')))) {
        Invoke-CyberR3Module $basePaths probe @('report')
    }
}
finally {
    Pop-Location
}

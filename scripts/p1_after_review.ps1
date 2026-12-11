<#
.SYNOPSIS
P1: every step after the P1-07 review, in the order of docs/p1_c01_v1_build.md (sections 0-7).

.DESCRIPTION
Runs, and stops at the first step that fails:
  1. p1_data.p107_record     once per batch (only when -Batch is given)          section 0
  2. p1_data.c01_v1          C01 v1, then a check of its report and SHA-256      sections 1-3
  3. p1_data.make_store      C04 v1 (refresh check against v0 when it exists)
  4. p1_data.make_store      C04 v1 CLAHE store (--clahe)
  5. p1_data.make_masks      lung masks on C04 v1 (PSPNet, CPU)                  section 6
  6. p1_data.lung_roi        C05 at margin 0.10, train + development
  7. p1_data.make_boxes      C06 full and cropped, train + development
  8. p1_data.release_v1      release index, notes, verify (re-runs 3-7 as no-ops)
  9. p1_data.handoff         the Kaggle extract                                  section 7
 10. p1_data.handoff verify
 11. p1_data.release verify --handoff --deep  on the extract
 12. build_parts.py --zip-extract              the upload zip
Then it prints the values to post and writes them to <OutDir>\p1_results.txt.

Every step is validation-first and leaves identical outputs untouched, so after a failure you fix
the cause and run the same command again. -NoCrop skips steps 5-6 and the cropped C06 (the
team's no_crop_arms fallback). Nothing here prints image or pair IDs.

.EXAMPLE
# From a PowerShell prompt in the repository (lists are comma-separated; -File cannot pass lists):
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\p1_after_review.ps1 -ProjectRoot D:\tb-p1-run -RawRoot D:\tb-triage\data\raw\tbx11k\TBX11K `
    -OutDir D:\tb-p1-out `
    -Inventory D:\tb-p1-review\p107_review_ledger_v0.csv, D:\tb-p1-review\p107_within_split_ledger_v0.csv `
    -Batch B01 -Mapping <revealed B01 mapping> -Commitment <posted sha256> `
    -Verdicts D:\tb-p1-review\verdicts_B01.csv -Reviewer P3 -Approver P4 `
    -Sanity D:\tb-p1-review\c05_sanity_thresholds.json -AllowPendingTrainOnly
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ProjectRoot,   # holds data\splits\tbx11k_splits_v0.csv; outputs go under it
    [Parameter(Mandatory = $true)][string]$RawRoot,       # TBX11K folder with imgs\ and annotations\json\
    [Parameter(Mandatory = $true)][string]$OutDir,        # recorded ledgers, the extract and p1_results.txt
    [Parameter(Mandatory = $true)][string[]]$Inventory,   # the two committed v0 ledgers (--inventory)
    [string[]]$Ledger,        # ledgers for c01_v1; default: -Inventory (recorded copies replace them after step 1)
    [string[]]$Batch,         # one entry per batch; the next five lists have the same length
    [string[]]$Mapping,
    [string[]]$Commitment,
    [string[]]$Verdicts,
    [string[]]$Reviewer,
    [string[]]$Approver,
    [string]$Sanity,          # D03 thresholds JSON: area_min, area_max, min_components, min_box_frac, max_edges
    [switch]$NoCrop,
    [switch]$AllowPendingTrainOnly,
    [string]$ReleaseId = "tbx11k-r1",
    [string]$WeightsDir,      # folder with pspnet_chestxray_best_model_4.pth (default: TorchXRayVision cache)
    [int]$MaskThreads = 1,
    [Parameter(Mandatory = $true)][string]$BuildParts,    # build_parts.py from the Kaggle training zip
    [string]$ZipOut,          # build_parts.py --out (default: its own out\ folder)
    [string]$Python           # python.exe to use (default: the one "py -3" starts)
)
$ErrorActionPreference = "Stop"

function Stop-Run([string]$Message) {
    Write-Host ""
    Write-Host "STOPPED: $Message" -ForegroundColor Red
    Write-Host "Later steps were not run. Fix the cause, then run the same command again." -ForegroundColor Red
    exit 1
}

function Invoke-Step([string]$Name, [string[]]$Arguments) {
    Write-Host ""
    Write-Host "== $Name" -ForegroundColor Cyan
    $ErrorActionPreference = "Continue"      # a native program's stderr is not a failure; its exit code is
    & $Python @Arguments
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) { Stop-Run "step '$Name' exited with code $code (see its messages above)." }
}

function Get-Sha256([string]$Path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLower() }

function Get-Full([string]$Path, [string]$What) {
    if (-not (Test-Path -LiteralPath $Path)) { Stop-Run "$What not found: $Path" }
    (Resolve-Path -LiteralPath $Path).Path
}

# ---------------------------------------------------------------- inputs
$Repo = Split-Path -Parent $PSScriptRoot
$ProjectRoot = Get-Full $ProjectRoot "project root"
$RawRoot = Get-Full $RawRoot "TBX11K raw root"
$null = Get-Full (Join-Path $RawRoot "imgs") "TBX11K imgs folder"
$v0Rel = "data/splits/tbx11k_splits_v0.csv"
$null = Get-Full (Join-Path $ProjectRoot $v0Rel) "C01 v0 (copy it into the project root)"
$Inventory = @($Inventory | ForEach-Object { Get-Full $_ "inventory ledger" })
if (-not $Ledger) { $Ledger = $Inventory }
$Ledger = @($Ledger | ForEach-Object { Get-Full $_ "ledger" })
$BuildParts = Get-Full $BuildParts "build_parts.py"
$n = $(if ($Batch) { @($Batch).Count } else { 0 })    # @($null).Count is 1 in Windows PowerShell
if ($Batch) {
    foreach ($list in @($Mapping, $Commitment, $Verdicts, $Reviewer, $Approver)) {
        if (@($list).Count -ne $n) { Stop-Run "-Batch has $n entries; -Mapping, -Commitment, -Verdicts, -Reviewer and -Approver need the same number." }
    }
}
$sanityRel = "artifacts/p1/c05_sanity_thresholds.json"
if (-not $NoCrop) {
    if (-not $Sanity) { Stop-Run "-Sanity (the D03 thresholds JSON) is needed for C05; or pass -NoCrop." }
    $Sanity = Get-Full $Sanity "sanity thresholds JSON"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path -LiteralPath $OutDir).Path
if (-not $Python) { $Python = (& py -3 -c "import sys; print(sys.executable)") }
if (-not $Python -or -not (Test-Path -LiteralPath $Python)) { Stop-Run "no Python found (py -3); pass -Python." }
$env:PYTHONPATH = "$Repo\src" + $(if ($env:PYTHONPATH) { ";$env:PYTHONPATH" } else { "" })
$env:PYTHONIOENCODING = "utf-8"
$extract = Join-Path $OutDir "extract"
$zipOutDir = $(if ($ZipOut) { $ZipOut } else { Join-Path (Split-Path -Parent $BuildParts) "out" })

Write-Host "code: $Repo\src   python: $Python"
Write-Host "project root: $ProjectRoot   out: $OutDir   release: $ReleaseId"

Push-Location -LiteralPath $ProjectRoot
try {
    # ------------------------------------------------------------ 1. record the batches (section 0)
    for ($i = 0; $i -lt $n; $i++) {
        $b = @($Batch)[$i]
        $recorded = Join-Path $OutDir "p107"
        $stepArgs = @("-m", "p1_data.p107_record", "--batch", $b, "--mapping", (Get-Full @($Mapping)[$i] "mapping"),
                      "--commitment", @($Commitment)[$i], "--verdicts", (Get-Full @($Verdicts)[$i] "verdicts"))
        foreach ($l in $Ledger) { $stepArgs += @("--ledger", $l) }
        $stepArgs += @("--out-dir", $recorded, "--reviewer", @($Reviewer)[$i], "--approver", @($Approver)[$i])
        Invoke-Step "P1-07 record batch $b" $stepArgs
        $Ledger = @($Ledger | ForEach-Object { Join-Path $recorded ("{0}.{1}.csv" -f [IO.Path]::GetFileNameWithoutExtension($_), $b) })
    }

    # ------------------------------------------------------------ 2. C01 v1 (sections 1-3)
    $v1Rel = "data/splits/tbx11k_splits_v1.csv"
    $c01Report = "artifacts/p1/c01_v1_report.json"
    $c01Changes = "artifacts/p1/c01_v1_changes.csv"
    # The build report is new on every run (time, publish state) and the release index names its SHA-256,
    # so a rerun keeps a passed build whose report records exactly these inputs, and the release stays the same.
    $built = $false
    if ((Test-Path -LiteralPath $c01Report) -and (Test-Path -LiteralPath $v1Rel)) {
        $old = Get-Content -Raw -LiteralPath $c01Report | ConvertFrom-Json
        $sameInputs = ((@($Ledger | ForEach-Object { Get-Sha256 $_ }) | Sort-Object) -join ",") -eq
                          ((@($old.inputs.ledgers | ForEach-Object { $_.sha256 }) | Sort-Object) -join ",") -and
                      ((@($Inventory | ForEach-Object { Get-Sha256 $_ }) | Sort-Object) -join ",") -eq
                          ((@($old.inputs.inventory | ForEach-Object { $_.sha256 }) | Sort-Object) -join ",") -and
                      $old.inputs.v0.sha256 -eq (Get-Sha256 $v0Rel)
        $built = $sameInputs -and $old.all_pass -eq $true -and $old.sha256 -eq (Get-Sha256 $v1Rel) -and
                 ($AllowPendingTrainOnly -or $old.pending_train_only -eq 0)
    }
    if ($built) {
        Write-Host ""
        Write-Host "== C01 v1 build: already built from these exact inputs (kept)" -ForegroundColor Cyan
    } else {
        $stepArgs = @("-m", "p1_data.c01_v1", "--v0", $v0Rel)
        foreach ($l in $Ledger) { $stepArgs += @("--ledger", $l) }
        foreach ($l in $Inventory) { $stepArgs += @("--inventory", $l) }
        $stepArgs += @("--out", $v1Rel, "--changes", $c01Changes, "--report", $c01Report)
        if ($AllowPendingTrainOnly) { $stepArgs += "--allow-pending-train-only" }
        Invoke-Step "C01 v1 build" $stepArgs
    }

    Write-Host ""
    Write-Host "== C01 v1 validation" -ForegroundColor Cyan
    $report = Get-Content -Raw -LiteralPath $c01Report | ConvertFrom-Json
    $c01Sha = Get-Sha256 $v1Rel
    if ($report.all_pass -ne $true) { Stop-Run "the C01 v1 report does not say all_pass." }
    if ($report.sha256 -ne $c01Sha) { Stop-Run "C01 v1 on disk does not have the SHA-256 its report validated." }
    $failed = @($report.checks | Where-Object { $_.pass -ne $true }).Count
    if ($failed -ne 0) { Stop-Run "$failed C01 v1 checks did not pass." }
    Write-Host "C01 v1: $(@($report.checks).Count) checks passed; SHA-256 $c01Sha"

    # ------------------------------------------------------------ 3-4. C04 v1 and the CLAHE store
    $previous = @()
    if (Test-Path -LiteralPath "data/processed/v0/manifest.parquet") {
        $previous = @("--previous-manifest", "data/processed/v0/manifest.parquet")
    } else {
        Write-Host "note: no C04 v0 store in the project root, so the v0 -> v1 refresh check is skipped"
    }
    $store = @("-m", "p1_data.make_store", "--raw-root", $RawRoot, "--version", "v1", "--c01", $v1Rel,
               "--c01-sha256", $c01Sha, "--project-root", $ProjectRoot)
    Invoke-Step "C04 v1 store" ($store + $previous)
    Invoke-Step "C04 v1 CLAHE store" ($store + "--clahe")

    # ------------------------------------------------------------ 5-7. masks, C05, C06
    $masks = "data/processed/v1/lung_masks.parquet"
    $masksReport = "artifacts/p1/c05_masks_v1_validation.json"
    $crop = @()
    if (-not $NoCrop) {
        $digest = (Get-Content -Raw -LiteralPath "artifacts/p1/c04_v1_validation.json" | ConvertFrom-Json).pixel_digest
        $stepArgs = @("-m", "p1_data.make_masks", "--project-root", $ProjectRoot, "--version", "v1", "--c01", $v1Rel,
                      "--c04-pixel-digest", $digest, "--threads", "$MaskThreads", "--resume")
        if ($WeightsDir) { $stepArgs += @("--cache-dir", (Get-Full $WeightsDir "weights folder")) }
        Invoke-Step "C05 lung masks (PSPNet)" $stepArgs

        New-Item -ItemType Directory -Force -Path "artifacts/p1" | Out-Null
        Copy-Item -LiteralPath $Sanity -Destination $sanityRel -Force
        Invoke-Step "C05 lung ROI" @("-m", "p1_data.lung_roi", "--project-root", $ProjectRoot, "--masks", $masks,
            "--masks-report", $masksReport, "--c04", "data/processed/v1/manifest.parquet", "--sanity", $sanityRel,
            "--margins", "0.10", "--splits", "train", "development")
        $crop = @("--c05", "data/processed/v1/lung_roi.parquet", "--margins", "0.10")
    }
    Invoke-Step "C06 boxes" (@("-m", "p1_data.make_boxes", "--raw-root", $RawRoot, "--data-root", $ProjectRoot,
        "--c01", $v1Rel, "--splits", "train", "development") + $crop)

    # ------------------------------------------------------------ 8. release (section 6)
    $stepArgs = @("-m", "p1_data.release_v1", "--raw-root", $RawRoot, "--data-root", $ProjectRoot,
                  "--release-id", $ReleaseId, "--c01-sha256", $c01Sha, "--c01-report", $c01Report,
                  "--c01-changes", $c01Changes, "--v0", $v0Rel, "--clahe") + $previous
    if (-not $NoCrop) {
        $stepArgs += @("--masks", $masks, "--masks-report", $masksReport, "--sanity", $sanityRel, "--margin", "0.10")
    }
    Invoke-Step "release_v1" $stepArgs

    # ------------------------------------------------------------ 9-11. handoff extract (section 7)
    $index = Join-Path $ProjectRoot "data\releases\$ReleaseId.json"
    if (Test-Path -LiteralPath (Join-Path $extract "extract_sha256.json")) {
        Write-Host ""
        Write-Host "== handoff extract: already built in $extract (checked by the next two steps)" -ForegroundColor Cyan
    } else {
        Invoke-Step "handoff extract" @("-m", "p1_data.handoff", "--index", $index, "--data-root", $ProjectRoot,
                                        "--out", $extract)
    }
    Invoke-Step "handoff verify" @("-m", "p1_data.handoff", "verify", $extract)
    $handoffIndex = Join-Path $extract "data\releases\$ReleaseId-handoff.json"
    Invoke-Step "release verify --handoff --deep" @("-m", "p1_data.release", "verify", "--index", $handoffIndex,
                                                    "--data-root", $extract, "--handoff", "--deep")

    # ------------------------------------------------------------ 12. upload zip
    $zipArgs = @($BuildParts, "--zip-extract", $extract)
    if ($ZipOut) { $zipArgs += @("--out", $ZipOut) }
    Invoke-Step "upload zip" $zipArgs
    $zip = Join-Path $zipOutDir "extract\p3_c01v1_extract.zip"
    if (-not (Test-Path -LiteralPath $zip)) { Stop-Run "the upload zip was not written: $zip" }
} finally {
    Pop-Location
}

# ---------------------------------------------------------------- values to post
$lines = @(
    "P1 release $ReleaseId, built from C01 v1",
    "C01 v1 SHA-256 (published C01 v1):                $c01Sha",
    "detector index SHA-256 (P1_RELEASE_INDEX_SHA256): $(Get-Sha256 (Join-Path $extract 'data\releases\tbx11k.json'))",
    "P1 index SHA-256:                                 $(Get-Sha256 $handoffIndex)",
    "extract_sha256.json SHA-256 (folder SHA):         $(Get-Sha256 (Join-Path $extract 'extract_sha256.json'))",
    "upload zip SHA-256:                               $(Get-Sha256 $zip)",
    "upload zip: $zip",
    "extract folder: $extract"
)
$results = Join-Path $OutDir "p1_results.txt"
Set-Content -LiteralPath $results -Value $lines -Encoding Ascii
Write-Host ""
Write-Host "ALL STEPS PASSED. Post these values (also in $results):" -ForegroundColor Green
$lines | ForEach-Object { Write-Host $_ }

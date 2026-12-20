param([int]$TrainPid = 28576)

$root = "D:\Hackthon\pj03"
$runDir = Join-Path $root "runs\detect\elephant_crossing_full30"
$log = Join-Path $runDir "train.log"
$csv = Join-Path $runDir "results.csv"
$note = Join-Path $runDir "finish_note.txt"
$totalEpochs = 30

function Get-Bar([double]$pct, [int]$width = 24) {
    $pct = [math]::Max(0, [math]::Min(100, $pct))
    $filled = [int][math]::Floor(($pct / 100) * $width)
    return ("#" * $filled) + ("." * ($width - $filled))
}

function Get-Line {
    if (-not (Test-Path $log)) { return $null }
    return Get-Content $log -Tail 40 | Select-String -Pattern '(\d+)/30' | Select-Object -Last 1
}

while ($true) {
    [Console]::Clear()
    $proc = Get-Process -Id $TrainPid -ErrorAction SilentlyContinue
    $line = Get-Line
    $epoch = 0
    $batch = 0
    if ($line) {
        if ($line.Line -match '(\d+)/30') { $epoch = [int]$matches[1] }
        if ($line.Line -match '(\d+)/1032') { $batch = [int]$matches[1] }
    }
    $epochPct = 0
    if ($epoch -gt 0 -or $batch -gt 0) {
        $epochPct = [math]::Min(100, ((($epoch - 1) + ($batch / 1032)) / $totalEpochs) * 100)
    }
    $epochBar = Get-Bar $epochPct

    $elapsed = "unknown"
    if ($proc) {
        $sec = [int]((Get-Date) - $proc.StartTime).TotalSeconds
        $elapsed = ("{0:D2}:{1:D2}:{2:D2}" -f [int]($sec / 3600), [int](($sec % 3600) / 60), ($sec % 60))
    }

    "ELEPHANT CROSSING LIVE TRAINING PROGRESS"
    "run: runs/detect/elephant_crossing_full30"
    ""
    "status       : $(if ($proc) { 'RUNNING' } else { 'STOPPED' })"
    "elapsed      : $elapsed"
    "epochs       : [$epochBar] $([math]::Round($epochPct, 1))%"
    "current      : epoch $epoch/$totalEpochs batch $batch/1032"
    ""

    if (Test-Path $csv) {
        $rows = @(Import-Csv $csv)
        if ($rows.Count -gt 0) {
            $best = $rows | Sort-Object { [double]$_.'metrics/mAP50(B)' } -Descending | Select-Object -First 1
            $latest = $rows[-1]
            $avgEpoch = ($rows | ForEach-Object { [double]$_.time } | Measure-Object -Average).Average
            $done = [double]$latest.epoch
            $eta = if ($avgEpoch -gt 0) { [int]($avgEpoch * ($totalEpochs - $done)) } else { -1 }
            $etaText = if ($eta -ge 0) { ("{0:D2}:{1:D2}:{2:D2}" -f [int]($eta / 3600), [int](($eta % 3600) / 60), ($eta % 60)) } else { "unknown" }
            "saved        : $($rows.Count) epoch(s)"
            "best         : ep$($best.epoch) mAP50=$($best.'metrics/mAP50(B)') mAP50-95=$($best.'metrics/mAP50-95(B)') P=$($best.'metrics/precision(B)') R=$($best.'metrics/recall(B)')"
            "latest       : ep$($latest.epoch) mAP50=$($latest.'metrics/mAP50(B)') mAP50-95=$($latest.'metrics/mAP50-95(B)')"
            "est. remaining: $etaText"
        }
    }

    $gpu = & nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>$null
    if ($gpu) { "gpu          : $($gpu[0])" }

    if (Test-Path $note) {
        ""
        "FINISHED. Final summary:"
        Get-Content $note
        ""
        "This window closes in 30 seconds."
        Start-Sleep -Seconds 30
        break
    }

    Start-Sleep -Seconds 3
}

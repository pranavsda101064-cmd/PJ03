param(
    [Parameter(Mandatory = $true)]
    [string]$JetsonHost,

    [string]$User = "l2m",

    [string]$Destination = "/home/l2m/pranav_physical_ai"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$assets = @(
    @{ Local = "models/detector_v2_best.pt"; Remote = "models/detector_v2_best.pt" },
    @{ Local = "models/classifier_animals92.pt"; Remote = "models/classifier_animals92.pt" },
    @{ Local = "yolo11n-pose.pt"; Remote = "yolo11n-pose.pt" },
    @{ Local = "models/face_detection_yunet_2023mar.onnx"; Remote = "models/face_detection_yunet_2023mar.onnx" },
    @{ Local = "models/face_recognition_sface_2021dec.onnx"; Remote = "models/face_recognition_sface_2021dec.onnx" },
    @{ Local = "data/evidence/track_demo.mp4"; Remote = "data/evidence/jetson_sample.mp4" }
)

$target = "${User}@${JetsonHost}"
& ssh $target "mkdir -p '$Destination/models' '$Destination/data/evidence'"
if ($LASTEXITCODE -ne 0) {
    throw "ssh failed while preparing remote directories"
}

foreach ($asset in $assets) {
    $localPath = Join-Path $repo $asset.Local
    if (-not (Test-Path -LiteralPath $localPath)) {
        throw "missing local asset: $localPath"
    }
    $remotePath = "${target}:${Destination}/$($asset.Remote)"
    Write-Host "copying $($asset.Local) -> $remotePath"
    & scp $localPath $remotePath
    if ($LASTEXITCODE -ne 0) {
        throw "scp failed for $($asset.Local)"
    }
}

Write-Host "assets copied to $Destination"

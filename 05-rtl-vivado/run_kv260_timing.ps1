param(
    [string]$VivadoBin = 'D:\vivado\2026.1\Vivado\bin',
    [ValidateRange(0.1, 10000.0)]
    [double]$PeriodNs = 10.0
)

$ErrorActionPreference = 'Stop'
$vivado = Join-Path $VivadoBin 'vivado.bat'
if (!(Test-Path -LiteralPath $vivado -PathType Leaf)) {
    throw "Vivado launcher not found: $vivado"
}
$build = New-Item -ItemType Directory -Path (
    Join-Path ([IO.Path]::GetTempPath()) ('da2-kv260-' + [guid]::NewGuid())
)
foreach ($file in @('kv260_ooc.tcl', 'tiny_digit_int8.sv')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $build.FullName
}
Push-Location -LiteralPath $build.FullName
try {
    Write-Host "KV260 build directory: $($build.FullName)"
    $period = $PeriodNs.ToString([Globalization.CultureInfo]::InvariantCulture)
    & $vivado -mode batch -source kv260_ooc.tcl -tclargs $period
    if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath route.dcp)) {
        throw "KV260 implementation did not finish. See $($build.FullName)\vivado.log"
    }
    Write-Host "See $($build.FullName)\route_timing.rpt for timing status."
} finally {
    Pop-Location
}

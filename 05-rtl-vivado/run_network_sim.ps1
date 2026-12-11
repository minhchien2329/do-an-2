param(
    [string]$VivadoBin = 'D:\vivado\2026.1\Vivado\bin'
)

$ErrorActionPreference = 'Stop'
$simulation = New-Item -ItemType Directory -Path (
    Join-Path ([IO.Path]::GetTempPath()) ('da2-network-' + [guid]::NewGuid())
)
foreach ($file in @('tiny_digit_int8.sv', 'tb_tiny_digit_int8.sv', 'network_vectors.mem', 'network_wave.tcl')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $simulation.FullName
}
Push-Location -LiteralPath $simulation.FullName
try {
    Write-Host "Simulation directory: $($simulation.FullName)"
    & (Join-Path $VivadoBin 'xvlog.bat') -sv tiny_digit_int8.sv tb_tiny_digit_int8.sv
    if ($LASTEXITCODE -ne 0) { throw 'xvlog failed' }
    & (Join-Path $VivadoBin 'xelab.bat') tb_tiny_digit_int8 -debug typical -s tiny_digit_sim
    if ($LASTEXITCODE -ne 0) { throw 'xelab failed' }
    & (Join-Path $VivadoBin 'xsim.bat') tiny_digit_sim -tclbatch network_wave.tcl -wdb network.wdb
    if ($LASTEXITCODE -ne 0) { throw 'xsim failed' }
    if (!(Select-String -LiteralPath xsim.log -Pattern 'PASS: 10/10 predictions and 100/100 INT32 logits match C' -Quiet)) {
        throw 'Simulation did not report the expected PASS'
    }
    Write-Host "Waveform: $(Join-Path $simulation.FullName 'network.wdb')"
} finally {
    Pop-Location
}

param(
    [ValidateSet('bram-sim','axi-sim','ooc','soc')][string]$Mode = 'bram-sim',
    [string]$VivadoBin = 'D:\vivado\2026.1\Vivado\bin',
    [string]$BuildRoot = 'D:\a2'
)
$ErrorActionPreference = 'Stop'
$run = New-Item -ItemType Directory -Path (
    Join-Path $BuildRoot ('da2-' + $Mode + '-' + [guid]::NewGuid().ToString('N').Substring(0,8))
)
Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../network_vectors.mem') -Destination $run.FullName
foreach ($name in @('tiny_digit_bram.sv','tiny_digit_axi.sv','tb_tiny_digit_bram.sv',
                    'tb_tiny_digit_axi.sv','bram_wave.tcl','bram_ooc.tcl','kv260_system.tcl','finish_soc.tcl')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $run.FullName
}

function Invoke-VivadoTool ([string]$Tool, [string[]]$Arguments) {
    & (Join-Path $VivadoBin "$Tool.bat") @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool failed, see $($run.FullName)" }
}

Push-Location -LiteralPath $run.FullName
try {
    Write-Host "Build directory: $($run.FullName)"
    switch ($Mode) {
        'bram-sim' {
            Invoke-VivadoTool xvlog @('-sv','tiny_digit_bram.sv','tb_tiny_digit_bram.sv')
            Invoke-VivadoTool xelab @('tb_tiny_digit_bram','-debug','typical','-s','bram_sim')
            Invoke-VivadoTool xsim @('bram_sim','-tclbatch','bram_wave.tcl','-wdb','bram_network.wdb')
            $pattern = 'PASS: 10/10 predictions and 100/100 INT32 logits match C'
        }
        'axi-sim' {
            Invoke-VivadoTool xvlog @('-sv','tiny_digit_bram.sv','tiny_digit_axi.sv','tb_tiny_digit_axi.sv')
            Invoke-VivadoTool xelab @('tb_tiny_digit_axi','-s','axi_sim')
            Invoke-VivadoTool xsim @('axi_sim','-runall')
            $pattern = 'PASS: AXI4-Lite load/start/done, 2 predictions and 20 logits match C'
        }
        'ooc' {
            Invoke-VivadoTool vivado @('-mode','batch','-source','bram_ooc.tcl','-tclargs','10')
        }
        'soc' {
            $boards = Join-Path (Split-Path $VivadoBin) 'data/xhub/boards/XilinxBoardStore/boards/Xilinx'
            try {
                Invoke-VivadoTool vivado @('-mode','batch','-source','kv260_system.tcl','-tclargs',$boards)
            } catch {
                if (!(Test-Path -LiteralPath 'project/da2_kv260.runs/synth_1/da2_soc_wrapper.dcp')) { throw }
                Write-Warning 'Project run failed after synthesis. Resuming implementation in one process.'
                Invoke-VivadoTool vivado @('-mode','batch','-log','resume.log','-journal','resume.jou',
                    '-source','finish_soc.tcl','-tclargs','project/da2_kv260.xpr')
            }
        }
    }
    if ($Mode -like '*-sim' -and !(Select-String -LiteralPath xsim.log -Pattern $pattern -SimpleMatch -Quiet)) {
        throw "Test did not report PASS, see $($run.FullName)\xsim.log"
    }
} finally {
    Pop-Location
}

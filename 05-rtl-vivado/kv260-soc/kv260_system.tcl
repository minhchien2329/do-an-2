# Run in a fresh working directory containing both RTL files.
set here [file dirname [file normalize [info script]]]
set part xck26-sfvc784-2LV-c
if {$argc >= 1} { set_param board.repoPaths [list [lindex $argv 0]] }
set board [get_board_parts -quiet xilinx.com:kv260_som:part0:2.0]
if {[llength $board] != 1} { error "KV260 SOM board preset 2.0 not found" }
create_project da2_kv260 ./project -part $part
set_property board_part $board [current_project]
add_files [list [file join $here tiny_digit_bram.sv] [file join $here tiny_digit_axi.sv]]
update_compile_order -fileset sources_1
create_bd_design da2_soc
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells ps]
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} CONFIG.PSU__FPGA_PL0_ENABLE {1} CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100}] [get_bd_cells ps]
# KV260 carrier preset routes the USB serial console through PS UART1.
set_property -dict [list CONFIG.PSU__UART1__PERIPHERAL__ENABLE {1} CONFIG.PSU__UART1__PERIPHERAL__IO {MIO 36 .. 37} CONFIG.PSU__CRL_APB__UART1_REF_CTRL__SRCSEL {IOPLL} CONFIG.PSU__CRL_APB__UART1_REF_CTRL__FREQMHZ {100}] [get_bd_cells ps]
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells axi]
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset reset
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant locked
create_bd_cell -type module -reference tiny_digit_axi accelerator
set slave [get_bd_intf_pins -quiet -of_objects [get_bd_cells accelerator]]
if {[llength $slave] != 1} { error "Expected one inferred AXI4-Lite slave, found: $slave" }
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_HPM0_FPD] [get_bd_intf_pins axi/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi/M00_AXI] $slave
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins ps/maxihpm0_fpd_aclk] [get_bd_pins axi/aclk] [get_bd_pins reset/slowest_sync_clk] [get_bd_pins accelerator/s_axi_aclk]
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins reset/ext_reset_in]
connect_bd_net [get_bd_pins locked/dout] [get_bd_pins reset/dcm_locked]
connect_bd_net [get_bd_pins reset/peripheral_aresetn] [get_bd_pins axi/aresetn] [get_bd_pins accelerator/s_axi_aresetn]
set seg [get_bd_addr_segs -of_objects $slave]
if {[llength $seg] != 1} { error "Expected one address segment, found: $seg" }
assign_bd_address -offset 0xA0000000 -range 0x00008000 -target_address_space [get_bd_addr_spaces ps/Data] $seg
validate_bd_design
save_bd_design
set bd [get_files da2_soc.bd]
add_files [make_wrapper -files $bd -top]
set_property top da2_soc_wrapper [current_fileset]
update_compile_order -fileset sources_1
puts "DA2: KV260 block design validated, accelerator base 0xA0000000"
if {$argc >= 2 && [lindex $argv 1] eq "bd-only"} { exit }
launch_runs impl_1 -to_step write_bitstream -jobs 2
wait_on_run impl_1
if {![string match "*Complete*" [get_property STATUS [get_runs impl_1]]]} {
    error "KV260 implementation failed: [get_property STATUS [get_runs impl_1]]"
}
open_run impl_1
report_timing_summary -report_unconstrained -file soc_timing.rpt
report_utilization -file soc_utilization.rpt
report_route_status -file soc_route_status.rpt
write_hw_platform -fixed -include_bit -force -file da2_kv260.xsa
puts "DA2: KV260 bitstream and XSA generated"

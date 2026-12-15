# Resume from the existing integrated synthesis checkpoint in one Vivado process.
if {$argc < 1} { error "Usage: finish_soc.tcl <project.xpr> ?export-only?" }
set_param general.maxThreads 2
open_project [lindex $argv 0]
if {$argc < 2 || [lindex $argv 1] ne "export-only"} {
    open_run synth_1
    opt_design
    place_design
    phys_opt_design
    route_design
    report_timing_summary -report_unconstrained -file soc_timing.rpt
    report_utilization -file soc_utilization.rpt
    report_route_status -file soc_route_status.rpt
    write_checkpoint -force soc_routed.dcp
    write_bitstream -force da2_soc_wrapper.bit
}
set bit [file normalize da2_soc_wrapper.bit]
if {![file exists $bit]} { error "Missing generated bitstream: $bit" }
set run_dir [get_property DIRECTORY [get_runs impl_1]]
file mkdir $run_dir
file copy -force $bit [file join $run_dir da2_soc_wrapper.bit]
if {[catch {write_hw_platform -fixed -include_bit -force -file da2_kv260.xsa} reason]} {
    puts "DA2: XSA bit inclusion unavailable ($reason); exporting hardware and bitstream separately."
    write_hw_platform -fixed -force -file da2_kv260.xsa
}
puts "DA2: KV260 bitstream and XSA generated"

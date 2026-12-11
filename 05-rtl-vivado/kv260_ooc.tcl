# Run in a separate build directory. Scope: accelerator only, no PS or pinout.
set part xck26-sfvc784-2LV-c
if {[llength [get_parts -quiet $part]] != 1} {
    error "KV260 part $part is not visible to this Vivado installation/license"
}
set period [expr {$argc > 0 ? [lindex $argv 0] : 10.0}]
if {$period <= 0} { error "Clock period must be positive" }
set source_dir [file dirname [file normalize [info script]]]
create_project -in_memory -part $part
read_verilog -sv [file join $source_dir tiny_digit_int8.sv]
set xdc [open kv260_ooc.xdc w]
puts $xdc "create_clock -name clk -period $period \[get_ports clk\]"
close $xdc
read_xdc kv260_ooc.xdc
synth_design -top tiny_digit_int8 -part $part -mode out_of_context
report_utilization -file synth_utilization.rpt
report_timing_summary -report_unconstrained -file synth_timing.rpt
write_checkpoint -force synth.dcp
opt_design
place_design
phys_opt_design
route_design
report_route_status -file route_status.rpt
report_utilization -file route_utilization.rpt
report_timing_summary -report_unconstrained -file route_timing.rpt
report_timing -delay_type max -max_paths 5 -file route_setup_paths.rpt
write_checkpoint -force route.dcp
puts "KV260 OOC reports are in [pwd]"

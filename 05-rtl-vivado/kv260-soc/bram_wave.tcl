foreach signal {load_we load_addr load_data start busy done logit_valid logit_index logit prediction dut/stage} {
    log_wave [get_objects /tb_tiny_digit_bram/$signal]
}
run all
quit

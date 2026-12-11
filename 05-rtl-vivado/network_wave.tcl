foreach signal {start busy done logit_valid logit_index logit prediction dut/stage} {
    log_wave [get_objects /tb_tiny_digit_int8/$signal]
}
run all
quit

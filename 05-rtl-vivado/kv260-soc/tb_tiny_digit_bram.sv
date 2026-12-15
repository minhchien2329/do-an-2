`timescale 1ns/1ps
module tb_tiny_digit_bram;
    logic clk = 0;
    always #5 clk = ~clk;
    logic rst = 1, start = 0, load_we = 0;
    logic [12:0] load_addr = 0;
    logic [31:0] load_data = 0;
    logic busy, done, logit_valid;
    logic [3:0] logit_index, prediction;
    logic signed [31:0] logit;
    localparam int SAMPLES = 10;
    localparam int HEADER = 5021;
    localparam int STRIDE = 796;
    localparam int CONV_CYCLES = 1568 * 4 * 9 + 784 * 4 * 72 + 144 * 4 * 144;
    localparam int TIMEOUT_NS = (5025 + SAMPLES * (784 + 5 * (CONV_CYCLES + 1440) + 20)) * 10;
    logic [31:0] vectors [0:HEADER + SAMPLES * STRIDE - 1];

    tiny_digit_bram dut (.*);

    task automatic load_word(input int addr, input logic [31:0] word);
        load_we = 1;
        load_addr = addr;
        load_data = word;
        @(negedge clk);
    endtask

    initial begin
        $readmemh("network_vectors.mem", vectors);
        if ($isunknown(vectors[HEADER + SAMPLES * STRIDE - 1]))
            $fatal(1, "Missing or incomplete vectors");
        repeat (2) @(negedge clk);
        rst = 0;
        for (int i = 0; i < 5018; i++) load_word(784 + i, vectors[3 + i]);
        for (int i = 0; i < 3; i++) load_word(5802 + i, vectors[i]);

        for (int sample = 0; sample < SAMPLES; sample++) begin
            int base, count;
            base = HEADER + sample * STRIDE;
            count = 0;
            for (int i = 0; i < 784; i++) load_word(i, vectors[base + i]);
            load_we = 0;
            start = 1;
            @(negedge clk);
            start = 0;
            do begin
                @(negedge clk);
                if (logit_valid) begin
                    if (count >= 10 || logit_index !== count[3:0] ||
                        logit !== $signed(vectors[base + 784 + count]))
                        $fatal(1, "Sample %0d logit %0d: RTL=%0d C=%0d",
                               sample, count, logit, $signed(vectors[base + 784 + count]));
                    count++;
                end
            end while (!done);
            if (count != 10 || prediction !== vectors[base + 794][3:0])
                $fatal(1, "Sample %0d argmax/count mismatch: class=%0d count=%0d", sample, prediction, count);
            $display("Sample %0d: label=%0d RTL=%0d C=%0d logits=%0d/10",
                     sample, vectors[base + 795], prediction, vectors[base + 794], count);
        end
        $display("PASS: %0d/10 predictions and %0d/100 INT32 logits match C", SAMPLES, SAMPLES * 10);
        $finish;
    end

    initial begin
        #TIMEOUT_NS;
        $fatal(1, "Network simulation timed out");
    end
endmodule

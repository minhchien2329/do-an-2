`timescale 1ns/1ps
module tb_conv1_int8;
    logic clk = 0;
    always #5 clk = ~clk;
    logic rst = 1, start = 0, load_we = 0;
    logic [9:0] load_addr = 0;
    logic [31:0] load_data = 0;
    logic busy, done, out_valid;
    logic [10:0] out_addr;
    logic [7:0] out_data;
    logic [31:0] vectors [0:2432];
    integer checked = 0;

    conv1_int8 dut (.*);

    initial begin
        $readmemh("conv1_sample0.mem", vectors);
        if ($isunknown(vectors[2432])) $fatal(1, "Missing or incomplete vector file");
        repeat (2) @(negedge clk);
        rst = 0;
        for (int i = 0; i < 865; i++) begin
            load_we = 1;
            load_addr = i;
            load_data = i == 864 ? vectors[0] : vectors[i + 1];
            @(negedge clk);
        end
        load_we = 0;
        start = 1;
        @(negedge clk);
        start = 0;
    end

    always @(negedge clk) begin
        if (out_valid) begin
            if (checked >= 1568 || out_addr !== checked[10:0]
                || out_data !== vectors[865 + checked][7:0])
                $fatal(1, "Mismatch at output %0d: address=%0d actual=%0d expected=%0d",
                       checked, out_addr, out_data, vectors[865 + checked][7:0]);
            checked = checked + 1;
        end
        if (done) begin
            if (checked != 1568) $fatal(1, "Wrong output count: %0d", checked);
            $display("PASS: Conv1 matched %0d/1568 C reference values", checked);
            $finish;
        end
    end

    initial begin
        #700000;
        $fatal(1, "Simulation timed out");
    end
endmodule

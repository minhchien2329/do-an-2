`timescale 1ns/1ps
module tb_tiny_digit_axi;
logic s_axi_aclk=0, s_axi_aresetn=0;
    always #5 s_axi_aclk=~s_axi_aclk;
    logic [14:0] s_axi_awaddr=0,s_axi_araddr=0;
    logic [2:0] s_axi_awprot=0,s_axi_arprot=0;
    logic s_axi_awvalid=0,s_axi_awready,s_axi_wvalid=0,s_axi_wready;
    logic [31:0] s_axi_wdata=0,s_axi_rdata;
    logic [3:0] s_axi_wstrb=4'hf;
    logic [1:0] s_axi_bresp,s_axi_rresp;
    logic s_axi_bvalid,s_axi_bready=0,s_axi_arvalid=0,s_axi_arready,s_axi_rvalid,s_axi_rready=0;
    logic [31:0] vectors [0:12980];
    tiny_digit_axi dut (.*);

    // Exercise both AW-before-W and W-before-AW independently.
    task automatic write_word(input int addr, input logic [31:0] data,
                              input logic [1:0] expected = 0);
        fork
            begin
                if (addr[2]) repeat (2) @(negedge s_axi_aclk);
                s_axi_awaddr=addr; s_axi_awvalid=1;
                do @(posedge s_axi_aclk); while (!s_axi_awready);
                @(negedge s_axi_aclk); s_axi_awvalid=0;
            end
            begin
                if (!addr[2]) repeat (2) @(negedge s_axi_aclk);
                s_axi_wdata=data; s_axi_wvalid=1;
                do @(posedge s_axi_aclk); while (!s_axi_wready);
                @(negedge s_axi_aclk); s_axi_wvalid=0;
            end
        join
        do @(negedge s_axi_aclk); while (!s_axi_bvalid);
        if (s_axi_bresp !== expected) $fatal(1, "AXI write 0x%h response %b", addr, s_axi_bresp);
        s_axi_bready=1;
        @(negedge s_axi_aclk); s_axi_bready=0;
    endtask

    task automatic read_word(input int addr, output logic [31:0] data);
        s_axi_araddr=addr; s_axi_arvalid=1;
        do @(posedge s_axi_aclk); while (!s_axi_arready);
        @(negedge s_axi_aclk); s_axi_arvalid=0;
        do @(negedge s_axi_aclk); while (!s_axi_rvalid);
        if (s_axi_rresp !== 0) $fatal(1, "AXI read 0x%h response %b", addr, s_axi_rresp);
        data=s_axi_rdata; s_axi_rready=1;
        @(negedge s_axi_aclk); s_axi_rready=0;
    endtask

    initial begin
        logic [31:0] result;
        int base;
        $readmemh("network_vectors.mem", vectors);
        repeat (2) @(negedge s_axi_aclk);
        s_axi_aresetn=1;
        for (int i=0; i<5018; i++) write_word('h1000 + 4*(784+i), vectors[3+i]);
        for (int i=0; i<3; i++) write_word('h1000 + 4*(5802+i), vectors[i]);
        for (int sample=0; sample<2; sample++) begin
            base=5021+796*sample;
            for (int i=0; i<784; i++) write_word('h1000+4*i, vectors[base+i]);
            write_word(0, 1);
            read_word(4, result);
            if (result !== 1) $fatal(1, "Busy/done not reset on start");
            write_word('h1000, 0, 2'b10);
            while (!result[1]) begin
                repeat (1000) @(negedge s_axi_aclk);
                read_word(4, result);
            end
            if (result !== 2) $fatal(1, "Bad completion status");
            read_word(8, result);
            if (result !== vectors[base+794]) $fatal(1, "Bad AXI prediction");
            for (int j=0; j<10; j++) begin
                read_word('h20+4*j, result);
                if (result !== vectors[base+784+j]) $fatal(1, "Bad AXI logit %0d", j);
            end
        end
        $display("PASS: AXI4-Lite load/start/done, 2 predictions and 20 logits match C");
        $finish;
    end
    initial begin
        #40000000;
        $fatal(1, "AXI simulation timeout");
    end
endmodule

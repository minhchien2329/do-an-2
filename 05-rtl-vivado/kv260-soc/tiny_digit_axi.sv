// AXI4-Lite bridge. Byte offsets: 0=start, 4=status, 8=class,
// 0x20..0x44=logits, 0x1000 + 4*n=core loader word n.
module tiny_digit_axi (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 s_axi_aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF S_AXI, ASSOCIATED_RESET s_axi_aresetn" *)
    input  logic s_axi_aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 s_axi_aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  logic s_axi_aresetn,
    input  logic [14:0] s_axi_awaddr,
    input  logic [2:0] s_axi_awprot,
    input  logic s_axi_awvalid,
    output logic s_axi_awready,
    input  logic [31:0] s_axi_wdata,
    input  logic [3:0] s_axi_wstrb,
    input  logic s_axi_wvalid,
    output logic s_axi_wready,
    output logic [1:0] s_axi_bresp,
    output logic s_axi_bvalid,
    input  logic s_axi_bready,
    input  logic [14:0] s_axi_araddr,
    input  logic [2:0] s_axi_arprot,
    input  logic s_axi_arvalid,
    output logic s_axi_arready,
    output logic [31:0] s_axi_rdata,
    output logic [1:0] s_axi_rresp,
    output logic s_axi_rvalid,
    input  logic s_axi_rready
);
    logic aw_pending, w_pending;
    logic [14:0] address;
    logic [31:0] write_data;
    logic [3:0] strobes;
    logic start, load_we, busy, done, completed, logit_valid;
    logic [12:0] load_addr;
    logic [31:0] load_data;
    logic [3:0] prediction, logit_index;
    logic signed [31:0] logit, results [0:9];

    tiny_digit_bram core (
        .clk(s_axi_aclk), .rst(!s_axi_aresetn), .start(start),
        .load_we(load_we), .load_addr(load_addr), .load_data(load_data),
        .busy(busy), .done(done), .logit_valid(logit_valid),
        .logit_index(logit_index), .prediction(prediction), .logit(logit)
    );

    assign s_axi_awready = s_axi_aresetn && !aw_pending && !s_axi_bvalid;
    assign s_axi_wready = s_axi_aresetn && !w_pending && !s_axi_bvalid;
    assign s_axi_arready = s_axi_aresetn && !s_axi_rvalid;

    always_ff @(posedge s_axi_aclk) begin
        if (!s_axi_aresetn) begin
            {aw_pending, w_pending, start, load_we, completed} <= '0;
            {s_axi_bvalid, s_axi_bresp, s_axi_rvalid, s_axi_rresp, s_axi_rdata} <= '0;
        end else begin
            start <= 0;
            load_we <= 0;
            if (logit_valid) results[logit_index] <= logit;
            if (done) completed <= 1;
            if (s_axi_awvalid && s_axi_awready) begin
                aw_pending <= 1;
                address <= s_axi_awaddr;
            end
            if (s_axi_wvalid && s_axi_wready) begin
                w_pending <= 1;
                write_data <= s_axi_wdata;
                strobes <= s_axi_wstrb;
            end
            if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 0;
            if (aw_pending && w_pending && !s_axi_bvalid) begin
                {aw_pending, w_pending} <= '0;
                s_axi_bvalid <= 1;
                s_axi_bresp <= 0;
                if (busy || start || strobes != 4'hf || address[1:0] != 0)
                    s_axi_bresp <= 2'b10;
                else if (address == 0) begin
                    if (write_data[0]) begin
                        start <= 1;
                        completed <= 0;
                    end
                end else if (address >= 15'h1000 && address < 15'h6ab4) begin
                    load_we <= 1;
                    load_addr <= (address - 15'h1000) >> 2;
                    load_data <= write_data;
                end else s_axi_bresp <= 2'b10;
            end
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 0;
            if (s_axi_arvalid && s_axi_arready) begin
                s_axi_rvalid <= 1;
                s_axi_rresp <= 0;
                s_axi_rdata <= 0;
                case (s_axi_araddr)
                    15'h0004: s_axi_rdata <= {30'd0, completed, busy || start};
                    15'h0008: s_axi_rdata <= {28'd0, prediction};
                    default: begin
                        if (s_axi_araddr >= 15'h0020 && s_axi_araddr <= 15'h0044 &&
                            s_axi_araddr[1:0] == 0 && completed)
                            s_axi_rdata <= results[(s_axi_araddr - 15'h0020) >> 2];
                        else s_axi_rresp <= 2'b10;
                    end
                endcase
            end
        end
    end
endmodule

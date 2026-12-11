// Sequential INT8 MAC shared by three Conv+Pool stages and Dense.
module tiny_digit_int8 (
    input logic clk, rst, start, load_we,
    input logic [12:0] load_addr,
    input logic [31:0] load_data,
    output logic busy, done, logit_valid,
    output logic [3:0] logit_index, prediction,
    output logic signed [31:0] logit
);
    logic signed [7:0] bank_a [0:783], bank_b [0:1567];
    logic signed [7:0] weights [0:4967];
    logic signed [31:0] biases [0:49];
    logic [4:0] shifts [0:2];
    logic [1:0] stage, position;
    logic [3:0] out_channel, in_channel, row, col, tap;
    logic [7:0] dense_index, pool_max;
    logic signed [31:0] acc, total, best_logit;
    logic signed [7:0] pixel;
    logic signed [15:0] product;
    logic [7:0] value, pooled;
    integer size, half_size, cin, cout, wbase, bbase;
    integer iy, ix, input_index, weight_index, output_index;

    function automatic logic [7:0] requant(input logic signed [31:0] sum,
                                          input logic [4:0] bits);
        logic [31:0] q, remainder, half;
        if (sum <= 0) return 0;
        q = $unsigned(sum) >> bits;
        if (bits != 0) begin
            half = 32'd1 << (bits - 1);
            remainder = $unsigned(sum) & ((half << 1) - 1);
            if (remainder > half || (remainder == half && q[0])) q = q + 1;
        end
        return q > 127 ? 8'd127 : q[7:0];
    endfunction

    always_comb begin
        case (stage)
            0: begin size=28; cin=1; cout=8; wbase=0; bbase=0; end
            1: begin size=14; cin=8; cout=16; wbase=72; bbase=8; end
            2: begin size=7; cin=16; cout=16; wbase=1224; bbase=24; end
            default: begin size=0; cin=0; cout=10; wbase=3528; bbase=40; end
        endcase
        half_size = size / 2;
        iy = 2 * int'(row) + int'(position[1]) + int'(tap) / 3 - 1;
        ix = 2 * int'(col) + int'(position[0]) + int'(tap) % 3 - 1;
        input_index = (int'(in_channel) * size + iy) * size + ix;
        output_index = (int'(out_channel) * half_size + int'(row)) * half_size + int'(col);
        pixel = 0;
        if (stage == 3) begin
            pixel = bank_b[dense_index];
            weight_index = wbase + 144 * int'(out_channel) + int'(dense_index);
        end else begin
            if (iy >= 0 && iy < size && ix >= 0 && ix < size)
                pixel = stage == 1 ? bank_b[input_index] : bank_a[input_index];
            weight_index = wbase + 9 * (int'(out_channel) * cin + int'(in_channel)) + int'(tap);
        end
        product = pixel * weights[weight_index];
        total = ((stage == 3 ? dense_index == 0 : in_channel == 0 && tap == 0)
                 ? biases[bbase + int'(out_channel)] : acc) + {{16{product[15]}}, product};
        value = stage == 3 ? 8'd0 : requant(total, shifts[stage]);
        pooled = value > pool_max ? value : pool_max;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            {busy, done, logit_valid, logit_index, logit, prediction, best_logit} <= '0;
            {stage, position, out_channel, in_channel, row, col, tap,
             dense_index, pool_max, acc} <= '0;
        end else begin
            done <= 0;
            logit_valid <= 0;
            if (!busy && load_we) begin
                if (load_addr < 784) bank_a[load_addr] <= load_data[7:0];
                else if (load_addr < 5752) weights[load_addr - 784] <= load_data[7:0];
                else if (load_addr < 5802) biases[load_addr - 5752] <= load_data;
                else if (load_addr < 5805) shifts[load_addr - 5802] <= load_data[4:0];
            end else if (!busy && start) begin
                busy <= 1;
                {stage, position, out_channel, in_channel, row, col, tap,
                 dense_index, pool_max, acc, prediction, best_logit} <= '0;
            end else if (busy && stage == 3) begin
                if (dense_index != 143) begin
                    acc <= total;
                    dense_index <= dense_index + 1'b1;
                end else begin
                    dense_index <= 0;
                    logit_valid <= 1;
                    logit_index <= out_channel;
                    logit <= total;
                    if (out_channel == 0 || total > best_logit) begin
                        best_logit <= total;
                        prediction <= out_channel;
                    end
                    if (out_channel == 9) begin
                        busy <= 0;
                        done <= 1;
                    end else out_channel <= out_channel + 1'b1;
                end
            end else if (busy) begin
                if (tap != 8) begin
                    acc <= total;
                    tap <= tap + 1'b1;
                end else begin
                    tap <= 0;
                    if (int'(in_channel) != cin - 1) begin
                        acc <= total;
                        in_channel <= in_channel + 1'b1;
                    end else begin
                        in_channel <= 0;
                        position <= position + 1'b1;
                        pool_max <= pooled;
                        if (position == 3) begin
                            pool_max <= 0;
                            if (stage == 1) bank_a[output_index] <= pooled;
                            else bank_b[output_index] <= pooled;
                            if (int'(col) != half_size - 1) col <= col + 1'b1;
                            else begin
                                col <= 0;
                                if (int'(row) != half_size - 1) row <= row + 1'b1;
                                else begin
                                    row <= 0;
                                    if (int'(out_channel) != cout - 1)
                                        out_channel <= out_channel + 1'b1;
                                    else begin
                                        out_channel <= 0;
                                        stage <= stage + 1'b1;
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
    end
endmodule

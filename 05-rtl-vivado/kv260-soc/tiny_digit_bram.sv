// Sequential INT8 MAC shared by three Conv+Pool stages and Dense.
module tiny_digit_bram (
    input logic clk, rst, start, load_we,
    input logic [12:0] load_addr,
    input logic [31:0] load_data,
    output logic busy, done, logit_valid,
    output logic [3:0] logit_index, prediction,
    output logic signed [31:0] logit
);
    (* ram_style = "block" *) logic signed [7:0] bank_a [0:1023], bank_b [0:2047];
    (* ram_style = "block" *) logic signed [7:0] weights [0:8191];
    // Biases 0..49, shifts 50..52. Both are loaded from the external port.
    (* ram_style = "block" *) logic signed [31:0] metadata [0:63];
    typedef enum logic [2:0] {SHIFT_READ, SHIFT_LATCH, ADDR, READ_RAM, MUL, SUM, COMMIT} phase_t;
    phase_t phase;
    logic [4:0] shift;
    logic [10:0] pixel_addr, pool_addr;
    logic [12:0] weight_addr;
    logic [5:0] meta_addr;
    logic valid_pixel;
    logic signed [7:0] a_read, b_read, w_read;
    logic signed [31:0] m_read;
    logic a_write, b_write;
    logic [10:0] a_write_addr;
    logic [7:0] a_write_data;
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
        case (stage)
            0: begin
                input_index = 28 * iy + ix;
                output_index = 196 * int'(out_channel) + 14 * int'(row) + int'(col);
                weight_index = 9 * int'(out_channel) + int'(tap);
            end
            1: begin
                input_index = 196 * int'(in_channel) + 14 * iy + ix;
                output_index = 49 * int'(out_channel) + 7 * int'(row) + int'(col);
                weight_index = wbase + 72 * int'(out_channel) + 9 * int'(in_channel) + int'(tap);
            end
            2: begin
                input_index = 49 * int'(in_channel) + 7 * iy + ix;
                output_index = 9 * int'(out_channel) + 3 * int'(row) + int'(col);
                weight_index = wbase + 144 * int'(out_channel) + 9 * int'(in_channel) + int'(tap);
            end
            default: begin
                input_index = int'(dense_index);
                output_index = 0;
                weight_index = wbase + 144 * int'(out_channel) + int'(dense_index);
            end
        endcase
        pixel = !valid_pixel ? 8'sd0 : (stage == 1 || stage == 3 ? b_read : a_read);
        value = requant(total, shift);
        pooled = value > pool_max ? value : pool_max;
        a_write = !rst && ((!busy && load_we && load_addr < 784) ||
                  (busy && phase == COMMIT && stage == 1 && tap == 8 &&
                   int'(in_channel) == cin - 1 && position == 3));
        a_write_addr = busy ? pool_addr : load_addr[10:0];
        a_write_data = busy ? pooled : load_data[7:0];
        b_write = !rst && busy && phase == COMMIT && (stage == 0 || stage == 2) &&
                  tap == 8 && int'(in_channel) == cin - 1 && position == 3;
    end

    // Synchronous read ports and one write port per inferred block RAM.
    always_ff @(posedge clk) begin
        if (a_write) bank_a[a_write_addr[9:0]] <= a_write_data;
        if (b_write) bank_b[pool_addr] <= pooled;
        if (!rst && !busy && load_we && load_addr >= 784 && load_addr < 5752)
            weights[load_addr - 784] <= load_data[7:0];
        if (!rst && !busy && load_we && load_addr >= 5752 && load_addr < 5805)
            metadata[load_addr - 5752] <= load_data;
        if (busy && phase == READ_RAM) begin
            a_read <= bank_a[pixel_addr[9:0]];
            b_read <= bank_b[pixel_addr];
            w_read <= weights[weight_addr];
        end
        if (busy && (phase == READ_RAM || phase == SHIFT_READ))
            m_read <= metadata[phase == SHIFT_READ ? 6'd50 + {4'd0, stage} : meta_addr];
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            phase <= SHIFT_READ;
            {busy, done, logit_valid, logit_index, logit, prediction, best_logit} <= '0;
            {stage, position, out_channel, in_channel, row, col, tap,
             dense_index, pool_max, acc} <= '0;
        end else begin
            done <= 0;
            logit_valid <= 0;
            if (!busy && !load_we && start) begin
                busy <= 1;
                phase <= SHIFT_READ;
                {stage, position, out_channel, in_channel, row, col, tap,
                 dense_index, pool_max, acc, prediction, best_logit} <= '0;
            end else if (busy && phase == SHIFT_READ) begin
                phase <= SHIFT_LATCH;
            end else if (busy && phase == SHIFT_LATCH) begin
                shift <= m_read[4:0];
                phase <= ADDR;
            end else if (busy && phase == ADDR) begin
                valid_pixel <= stage == 3 || (iy >= 0 && iy < size && ix >= 0 && ix < size);
                pixel_addr <= input_index[10:0];
                pool_addr <= output_index[10:0];
                weight_addr <= weight_index[12:0];
                meta_addr <= 6'(bbase + int'(out_channel));
                phase <= READ_RAM;
            end else if (busy && phase == READ_RAM) begin
                phase <= MUL;
            end else if (busy && phase == MUL) begin
                product <= pixel * w_read;
                phase <= SUM;
            end else if (busy && phase == SUM) begin
                total <= ((stage == 3 ? dense_index == 0 : in_channel == 0 && tap == 0)
                          ? m_read : acc) + {{16{product[15]}}, product};
                phase <= COMMIT;
            end else if (busy && stage == 3) begin
                phase <= ADDR;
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
                phase <= ADDR;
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
                                        if (stage != 2) phase <= SHIFT_READ;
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

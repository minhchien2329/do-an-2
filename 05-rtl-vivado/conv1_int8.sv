module conv1_int8 (
    input logic clk, rst, start,
    input logic load_we,
    input logic [9:0] load_addr,
    input logic [31:0] load_data,
    output logic busy, done, out_valid,
    output logic [10:0] out_addr,
    output logic [7:0] out_data
);
    // Loader map: image 0..783, weights 784..855, bias 856..863, shift 864.
    logic signed [7:0] pixels [0:783], weights [0:71];
    logic signed [31:0] biases [0:7];
    logic [4:0] shift;
    logic [2:0] channel;
    logic [3:0] row, col, tap;
    logic [1:0] position;
    logic [7:0] pool_max;
    logic signed [31:0] acc, total;
    logic signed [15:0] product;
    logic signed [7:0] pixel;
    logic [7:0] value, best;
    integer iy, ix;
    logic [10:0] index;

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
        iy = 2 * int'(row) + int'(position[1]) + int'(tap) / 3 - 1;
        ix = 2 * int'(col) + int'(position[0]) + int'(tap) % 3 - 1;
        pixel = 0;
        if (iy >= 0 && iy < 28 && ix >= 0 && ix < 28)
            pixel = pixels[iy * 28 + ix];
        product = pixel * weights[9 * int'(channel) + int'(tap)];
        total = (tap == 0 ? biases[channel] : acc) + {{16{product[15]}}, product};
        value = requant(total, shift);
        best = value > pool_max ? value : pool_max;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            busy <= 0;
            done <= 0;
            out_valid <= 0;
            out_addr <= 0;
            out_data <= 0;
            {channel, row, col, tap, position, pool_max, index, acc} <= '0;
        end else begin
            done <= 0;
            out_valid <= 0;
            if (!busy && load_we) begin
                if (load_addr < 784) pixels[load_addr] <= load_data[7:0];
                else if (load_addr < 856) weights[load_addr - 784] <= load_data[7:0];
                else if (load_addr < 864) biases[load_addr - 856] <= load_data;
                else if (load_addr == 864) shift <= load_data[4:0];
            end else if (!busy && start) begin
                busy <= 1;
                {channel, row, col, tap, position, pool_max, index, acc} <= '0;
            end else if (busy) begin
                if (tap != 8) begin
                    acc <= total;
                    tap <= tap + 1'b1;
                end else begin
                    tap <= 0;
                    position <= position + 1'b1;
                    pool_max <= best;
                    if (position == 3) begin
                        out_valid <= 1;
                        out_addr <= index;
                        out_data <= best;
                        index <= index + 1'b1;
                        pool_max <= 0;
                        if (col != 13) col <= col + 1'b1;
                        else begin
                            col <= 0;
                            if (row != 13) row <= row + 1'b1;
                            else begin
                                row <= 0;
                                if (channel != 7) channel <= channel + 1'b1;
                                else begin
                                    busy <= 0;
                                    done <= 1;
                                end
                            end
                        end
                    end
                end
            end
        end
    end
endmodule

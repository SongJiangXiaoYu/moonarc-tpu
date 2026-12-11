// fp32_to_fp8.v —— FP32 -> FP8 E4M3，RNE 舍入，溢出饱和 +-448，NaN -> 0x7F
//
// 与 sw/moonarc_quant/fp8.py::encode_e4m3 bit-exact：
//   * NaN(含 inf 尾数非零) -> 0x7F；inf -> 饱和 0x7E / 0xFE
//   * |x| >= 2^-6：规格化域舍入（q=3bit，RNE），ee=15&q=7 为保留 NaN 码
//     -> 一律饱和 0x7E；ee>15 -> 饱和
//   * |x| < 2^-6：2^-9 网格 RNE 舍入，i>=8 进位到最小规格化 2^-6（码 0x08）
//   * ±0 -> 0x00 / 0x80
module fp32_to_fp8 (
    input  [31:0] x,
    output reg [7:0] y
);
    reg        s;
    reg [7:0]  e;
    reg [22:0] m;
    reg [23:0] sig;
    reg [7:0]  ee;
    reg [4:0]  q4;
    reg [4:0]  qi, i;
    reg        rnd, st;
    integer    E, shift;

    always @(*) begin
        s = x[31];
        e = x[30:23];
        m = x[22:0];
        y = 8'h00;

        if (e == 8'hFF) begin
            if (m != 23'h0) y = 8'h7F;              // NaN -> 0x7F
            else            y = {s, 7'b1111110};    // inf -> 饱和
        end else if (e == 8'h00) begin
            y = {s, 7'b0000000};                    // 0 / FP32 次规格化 -> 0
        end else begin
            E = e - 127;
            sig = {1'b1, m};
            if (E > 8) begin
                y = {s, 7'b1111110};                // |x| >= 512 -> 饱和
            end else if (E >= -6) begin
                // 规格化域（E4M3 ee = E+7, 1..15）
                ee = E + 7;
                q4 = {2'b00, m[22:20]};
                rnd = m[19];
                st  = |m[18:0];
                if (rnd && (st || q4[0])) q4 = q4 + 5'd1;
                if (q4[3]) begin                    // 尾数进位 -> 指数 +1
                    q4 = 5'd0;
                    ee = ee + 8'd1;
                end
                if (ee > 8'd15)          y = {s, 7'b1111110};
                else if (ee == 8'd15 && q4[2:0] == 3'd7)
                                         y = {s, 7'b1111110}; // NaN 码保留 -> 饱和
                else                     y = {s, ee[3:0], q4[2:0]};
            end else begin
                // 次规格化域：网格 2^-9，i = RNE(|x| * 512)
                shift = 14 - E;                     // >= 21
                qi = 5'd0; rnd = 1'b0; st = 1'b0;
                if      (shift == 21) begin qi = {2'b00, sig[23:21]}; rnd = sig[20]; st = |sig[19:0]; end
                else if (shift == 22) begin qi = {3'b000, sig[23:22]}; rnd = sig[21]; st = |sig[20:0]; end
                else if (shift == 23) begin qi = {4'b0000, sig[23]}; rnd = sig[22]; st = |sig[21:0]; end
                else if (shift == 24) begin qi = 5'd0; rnd = sig[23]; st = |sig[22:0]; end
                else                  begin qi = 5'd0; rnd = 1'b0;   st = 1'b1;    end // < 2^-10 -> 0
                i = qi;
                if (rnd && (st || i[0])) i = i + 5'd1;
                if (i >= 5'd8) y = {s, 7'b0001000}; // 进位到 2^-6
                else           y = {s, 4'b0000, i[2:0]};
            end
        end
    end
endmodule

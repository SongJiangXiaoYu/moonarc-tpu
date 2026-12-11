// fp8_to_fp32.v —— FP8 E4M3 -> FP32 精确解码（组合）
//   语义 = moonarc_quant.fp8.decode_e4m3：指数 rebias 7->127，尾数左移 20，
//   次规格化 m*2^-9；0x7E -> 448.0；0x7F/0xFF -> FP32 NaN(0x7FC00000)；符号保留。
//   与 fp8_e4m3_mul 内部解码逐 bit 一致（乘 1.0 通路等价）。
module fp8_to_fp32 (
    input  [7:0]  x,
    output [31:0] y
);
    wire        s = x[7];
    wire [3:0]  e = x[6:3];
    wire [2:0]  m = x[2:0];
    wire        is_nan = (e == 4'hF) && (m == 3'h7);
    wire        is_zero = (e == 4'h0) && (m == 3'h0);
    wire        is_sub = (e == 4'h0) && (m != 3'h0);

    wire [7:0]  e_norm = e + 8'd120;            // e-7+127
    wire [22:0] m_norm = {m, 20'h0};
    // 次规格化：m*2^-9 = 1.f x 2^E（m=1: E=-9; m=2,3: E=-8; m=4..7: E=-7）
    wire [7:0]  e_sub = (m[2:1] == 2'b00) ? 8'd118 :
                        (m[2] == 1'b0)   ? 8'd119 : 8'd120;
    wire [22:0] m_sub = (m[2:1] == 2'b00) ? 23'd0 :
                        (m[2] == 1'b0)   ? {m[0], 22'd0} : {m[1:0], 21'd0};
    wire [31:0] v_sub  = {1'b0, e_sub, m_sub};
    wire [31:0] v_norm = {1'b0, e_norm, m_norm};
    wire [31:0] v_zero = 32'h00000000;
    wire [31:0] v_nan  = 32'h7FC00000;

    wire [31:0] mag = is_nan ? v_nan :
                      is_zero ? v_zero :
                      is_sub ? v_sub : v_norm;
    assign y = is_nan ? 32'h7FC00000 : {s, mag[30:0]};   // NaN 解码恒 +NaN（黄金契约）
endmodule

// fp32_scale2.v —— FP32 精确乘 2^n（ISA v0.2 2.1.2 expscale 语义）
//   out = FP32_RNE(y x 2^n)：正规->正规精确；次规格化区单次 RNE；
//   上溢饱和 ±0x7F7FFFFF；下溢（低于最小次规格化半值以下）-> 0；NaN -> 0x7FC00000。
module fp32_scale2 (
    input  [31:0] y,
    input  signed [12:0] n,          // ±4096（覆盖 expf 钳位 ±2048）
    output [31:0] out
);
    wire        s = y[31];
    wire [7:0]  e = y[30:23];
    wire [22:0] m = y[22:0];
    wire is_zero = (e == 8'd0) && (m == 23'd0);
    wire is_nan  = (e == 8'hFF) && (m != 23'd0);
    wire is_inf  = (e == 8'hFF) && (m == 23'd0);

    // 规格化 y = 1.f x 2^Ey（次规格化提升）
    wire [5:0] z = (e != 8'd0) ? 6'd0 : (
        m[22] ? 6'd1 : m[21] ? 6'd2 : m[20] ? 6'd3 : m[19] ? 6'd4 :
        m[18] ? 6'd5 : m[17] ? 6'd6 : m[16] ? 6'd7 : m[15] ? 6'd8 :
        m[14] ? 6'd9 : m[13] ? 6'd10 : m[12] ? 6'd11 : m[11] ? 6'd12 :
        m[10] ? 6'd13 : m[9] ? 6'd14 : m[8] ? 6'd15 : m[7] ? 6'd16 :
        m[6] ? 6'd17 : m[5] ? 6'd18 : m[4] ? 6'd19 : m[3] ? 6'd20 :
        m[2] ? 6'd21 : m[1] ? 6'd22 : 6'd23);
    wire [22:0] mn = (e != 8'd0) ? m : (m << z);
    wire signed [11:0] Ey = (e != 8'd0) ? ($signed({4'd0, e}) - 12'sd127)
                                        : (-12'sd126 - $signed({6'd0, z}));
    wire signed [12:0] Enew13 = $signed({{1{Ey[11]}}, Ey}) + n;   // 新指数
    wire signed [12:0] Enew = Enew13;

    // 正规路径（Enew >= -126）：精确
    wire [7:0] e_norm = Enew[7:0] + 8'd127;

    // ---- 次规格化（Enew < -126）：k = round(1.f x 2^(Enew+149))；右移 ss = -(Enew+126)（>=1）
    wire signed [12:0] ss = -13'sd126 - Enew;       // 1.f 右移位数
    wire [23:0] f = {1'b1, mn};                    // 1.f
    wire ss_big = (ss >= 12'sd24);
    wire [4:0] ss5 = ss_big ? 5'd0 : ss[4:0];
    wire [23:0] shifted = ss_big ? 24'd0 : (f >> ss5);
    wire s_stk = ss_big ? (|f) : |(f & ((24'd1 << (ss5 - 5'd1)) - 24'd1));
    wire s_g = ss_big ? 1'b0 : (((f >> (ss5 - 5'd1)) & 24'd1) != 0);
    wire s_rnd = s_g && (s_stk || shifted[0]);
    wire [23:0] k24 = shifted + {23'd0, s_rnd};
    wire sub_norm = k24[23];
    wire [22:0] s_mant = sub_norm ? 23'd0 : k24[22:0];

    assign out = is_nan ? {1'b0, 8'hFF, 23'h400000} :
                 is_inf ? {s, 8'hFE, 23'h7FFFFF} :               // INF 输入按上溢饱和 ±max
                 is_zero ? y :
                 (Enew >= 13'sd128) ? {s, 8'hFE, 23'h7FFFFF} :   // 上溢饱和 ±max
                 (Enew >= -13'sd126) ? {s, e_norm, mn} :          // 精确
                 sub_norm ? {s, 8'd01, 23'd0} :                   // 进位最小正规
                 {s, 8'd0, s_mant};
endmodule

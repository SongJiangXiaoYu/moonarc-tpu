// fp8_e4m3_mul.v —— FP8 E4M3 x FP8 E4M3 -> FP32（乘积精确到 FP32，无舍入）
//
// 语义（docs/ISA-Moonarc-v0.1.md 2.1 节，与 sw/moonarc_quant/fp8.py bit-exact）：
//   * FP8 E4M3: 1 符号 + 4 指数(bias 7) + 3 尾数；NaN = 指数15 & 尾数7；
//     无 inf（指数15 尾数<=6 为有限值，最大 448.0）
//   * 4bit 尾数 x 4bit 尾数 = 8bit 尾数，乘积无舍入，结果精确落在 FP32
//   * 零（含 -0）-> 有符号 FP32 零；NaN 输入 -> 0x7FC00000
module fp8_e4m3_mul (
    input  [7:0]  a,
    input  [7:0]  b,
    output reg [31:0] p
);
    reg        sa, sb, sp;
    reg [3:0]  ea, eb;
    reg [2:0]  ma, mb;
    reg        nan_a, nan_b;
    reg [3:0]  sig_a, sig_b;
    reg [7:0]  sig_p;
    reg [7:0]  shifted;
    reg [8:0]  efr;
    integer    exp_a, exp_b, exp_p, msb;

    always @(*) begin
        sa = a[7]; ea = a[6:3]; ma = a[2:0];
        sb = b[7]; eb = b[6:3]; mb = b[2:0];
        nan_a = (ea == 4'hF) && (ma == 3'h7);
        nan_b = (eb == 4'hF) && (mb == 3'h7);
        sp    = sa ^ sb;

        if (nan_a || nan_b) begin
            // NaN -> 规范 quiet NaN
            p = 32'h7FC00000;
        end else begin
            // 解码：值 = sig * 2^exp（sig 4bit 整数）
            if (ea == 4'h0) begin sig_a = {1'b0, ma}; exp_a = -9;    end
            else              begin sig_a = {1'b1, ma}; exp_a = ea - 10; end
            if (eb == 4'h0) begin sig_b = {1'b0, mb}; exp_b = -9;    end
            else              begin sig_b = {1'b1, mb}; exp_b = eb - 10; end

            sig_p = sig_a * sig_b;          // 8bit 精确乘积
            exp_p = exp_a + exp_b;

            if (sig_p == 8'h00) begin
                p = {sp, 31'h00000000};     // 有符号零
            end else begin
                // 归一化到 FP32：1.mmmm0..0 x 2^E
                if      (sig_p[7]) msb = 7;
                else if (sig_p[6]) msb = 6;
                else if (sig_p[5]) msb = 5;
                else if (sig_p[4]) msb = 4;
                else if (sig_p[3]) msb = 3;
                else if (sig_p[2]) msb = 2;
                else if (sig_p[1]) msb = 1;
                else               msb = 0;
                shifted = sig_p << (7 - msb);
                efr = exp_p + msb + 127;    // 乘积指数范围 -> 必为 FP32 规格化
                p = {sp, efr[7:0], shifted[6:0], 16'h0000};
            end
        end
    end
endmodule

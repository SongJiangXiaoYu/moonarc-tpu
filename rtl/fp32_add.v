// fp32_add.v —— FP32 + FP32，IEEE-754 单精度，RNE 舍入
//
// 实现：尾数用精确整数运算（对齐差 d<=25 走 50bit 精确加/减 + 归一化 + RNE；
// d>25 时结果必为大数本身），无近似 sticky 误差，逐 bit 符合 IEEE-754：
//   * NaN 输入 -> 0x7FC00000；inf 支持（inf-inf -> NaN）
//   * ±0 规则：(+0)+(-0)=+0，(-0)+(-0)=-0，x+0=x
//   * 溢出 -> inf（下游 fp32_to_fp8 饱和到 +-448）
//   * 下溢到次规格化域时结果精确（FP32 加法次规格化结果必可精确表示）
//
// v0.1.1 时序修复（G1 综合定位：50bit 纹波进位链 + 50 级优先编码是关键路径）：
//   * 加/减法换 4bit 分组 + Kogge-Stone 前缀超前进位（cla_add），进位深度 O(log)
//   * msb50 换平衡二分编码，深度 50 级 -> ~10 级门
//   * 舍入进位 q+1 复用 cla_add
//   行为与 v0.1 逐 bit 一致（tb_fp32_add 2534 项断言 + 全链 bit-exact 回归押阵）。
module cla_add #(parameter W = 50) (
    input  [W-1:0] x,
    input  [W-1:0] y,
    input          cin,
    output [W-1:0] sum
);
    // 4bit 分组 + 组间 Kogge-Stone 前缀
    localparam NB = (W + 3) / 4;

    wire [W-1:0] p = x ^ y;
    wire [W-1:0] g = x & y;

    wire [NB-1:0] bp, bg;          // 组传播/生成
    genvar k, i;
    generate
        for (k = 0; k < NB; k = k + 1) begin : blk
            localparam LO = 4 * k;
            localparam HI = ((4 * k + 4) > W) ? (W - 1) : (4 * k + 3);
            localparam BW = HI - LO + 1;
            wire [BW-1:0] pp = p[HI:LO];
            wire [BW-1:0] gg = g[HI:LO];
            wire [BW-1:0] ge;
            assign ge[0] = gg[0];
            for (i = 1; i < BW; i = i + 1) begin : ge_l
                assign ge[i] = gg[i] | (pp[i] & ge[i-1]);
            end
            assign bp[k] = &pp;
            assign bg[k] = ge[BW-1];
        end
    endgenerate

    // 组间 Kogge-Stone 前缀（4 级倍增，覆盖 NB<=16 组）
    wire [NB-1:0] PP [0:4];
    wire [NB-1:0] GG [0:4];
    assign PP[0] = bp;
    assign GG[0] = bg;
    generate
        for (i = 0; i < 4; i = i + 1) begin : ks
            for (k = 0; k < NB; k = k + 1) begin : ksbit
                if (k >= (1 << i)) begin : hi
                    assign GG[i+1][k] = GG[i][k] | (PP[i][k] & GG[i][k - (1<<i)]);
                    assign PP[i+1][k] = PP[i][k] & PP[i][k - (1<<i)];
                end else begin : lo
                    assign GG[i+1][k] = GG[i][k];
                    assign PP[i+1][k] = PP[i][k];
                end
            end
        end
    endgenerate

    // 逐位求和
    generate
        for (k = 0; k < NB; k = k + 1) begin : sumblk
            localparam LO = 4 * k;
            localparam HI = ((4 * k + 4) > W) ? (W - 1) : (4 * k + 3);
            localparam BW = HI - LO + 1;
            wire blk_cin = (k == 0) ? cin :
                           (GG[4][k-1] | (PP[4][k-1] & cin));
            wire [BW-1:0] cb;
            assign cb[0] = blk_cin;
            for (i = 1; i < BW; i = i + 1) begin : cb_l
                assign cb[i] = g[LO+i-1] | (p[LO+i-1] & cb[i-1]);
            end
            for (i = 0; i < BW; i = i + 1) begin : s_l
                assign sum[LO+i] = p[LO+i] ^ cb[i];
            end
        end
    endgenerate
endmodule

module fp32_add (
    input  [31:0] a,
    input  [31:0] b,
    output reg [31:0] y
);
    reg         sa, sb, sx, sy, sub, x_is_a;
    reg [7:0]   ea, eb;
    reg [22:0]  ma, mb;
    reg         nan_a, nan_b, inf_a, inf_b, zero_a, zero_b;
    reg [23:0]  sig_a, sig_b, sig_x, sig_y;
    integer     exp_a, exp_b, ex, ey, d, msb, shift, exp_res, mshift;
    reg [49:0]  xbig, ybig, mask;
    wire [49:0] big_add, big_sub, big;
    reg [24:0]  q;
    reg         rnd, st;
    reg [7:0]   efin;
    reg [22:0]  msub;

    // 50bit 精确加/减（v0.1.1：分组超前进位；sub 走补码，结果非负）
    cla_add #(.W(50)) u_addp (.x(xbig), .y(ybig),     .cin(1'b0), .sum(big_add));
    cla_add #(.W(50)) u_subs (.x(xbig), .y(~ybig),    .cin(1'b1), .sum(big_sub));
    assign big = sub ? big_sub : big_add;

    // 25bit 舍入进位 q+1：函数内联（纯阻塞语义，避免组合块内经 wire 自反馈的
    // 零延迟死循环）；进位为 AND 链，深度 O(W) 但单门/级
    function [24:0] inc25;
        input [24:0] v;
        integer j;
        reg carry;
        begin
            inc25 = v;
            carry = 1'b1;
            for (j = 0; j < 25; j = j + 1) begin
                inc25[j] = v[j] ^ carry;
                carry = v[j] & carry;
            end
        end
    endfunction

    // 50bit 最高位位置：7 片优先 + 片内 casez 编码（v0.1.1 平衡化）
    function [2:0] enc8;
        input [7:0] w;
        begin
            casez (w)
                8'b1???????: enc8 = 3'd7;
                8'b01??????: enc8 = 3'd6;
                8'b001?????: enc8 = 3'd5;
                8'b0001????: enc8 = 3'd4;
                8'b00001???: enc8 = 3'd3;
                8'b000001??: enc8 = 3'd2;
                8'b0000001?: enc8 = 3'd1;
                default:     enc8 = 3'd0;
            endcase
        end
    endfunction

    function integer msb50;
        input [49:0] v;
        begin
            if      (|v[49:42]) msb50 = 42 + enc8(v[49:42]);
            else if (|v[41:34]) msb50 = 34 + enc8(v[41:34]);
            else if (|v[33:26]) msb50 = 26 + enc8(v[33:26]);
            else if (|v[25:18]) msb50 = 18 + enc8(v[25:18]);
            else if (|v[17:10]) msb50 = 10 + enc8(v[17:10]);
            else if (|v[9:2])   msb50 = 2  + enc8(v[9:2]);
            else if (v[1])      msb50 = 1;
            else                msb50 = 0;
        end
    endfunction

    always @(*) begin
        sa = a[31]; ea = a[30:23]; ma = a[22:0];
        sb = b[31]; eb = b[30:23]; mb = b[22:0];
        nan_a  = (ea == 8'hFF) && (ma != 23'h0);
        nan_b  = (eb == 8'hFF) && (mb != 23'h0);
        inf_a  = (ea == 8'hFF) && (ma == 23'h0);
        inf_b  = (eb == 8'hFF) && (mb == 23'h0);
        zero_a = (ea == 8'h00) && (ma == 23'h0);
        zero_b = (eb == 8'h00) && (mb == 23'h0);

        y = 32'h7FC00000;
        xbig = 50'h0; ybig = 50'h0; sub = 1'b0;
        if (nan_a || nan_b) begin
            y = 32'h7FC00000;
        end else if (inf_a && inf_b) begin
            if (sa == sb) y = {sa, 8'hFF, 23'h0};
            else          y = 32'h7FC00000;
        end else if (inf_a) begin
            y = a;
        end else if (inf_b) begin
            y = b;
        end else if (zero_a && zero_b) begin
            y = {sa & sb, 31'h00000000};
        end else if (zero_a) begin
            y = b;
        end else if (zero_b) begin
            y = a;
        end else begin
            // 有限非零：值 = sig * 2^(exp-23)
            if (ea == 8'h00) begin sig_a = {1'b0, ma}; exp_a = -126;   end
            else               begin sig_a = {1'b1, ma}; exp_a = ea - 127; end
            if (eb == 8'h00) begin sig_b = {1'b0, mb}; exp_b = -126;   end
            else               begin sig_b = {1'b1, mb}; exp_b = eb - 127; end

            // 取较大者为 x（精确比较）
            if ((exp_a > exp_b) || ((exp_a == exp_b) && (sig_a >= sig_b))) begin
                sig_x = sig_a; ex = exp_a; sx = sa;
                sig_y = sig_b; ey = exp_b; sy = sb;
                x_is_a = 1'b1;
            end else begin
                sig_x = sig_b; ex = exp_b; sx = sb;
                sig_y = sig_a; ey = exp_a; sy = sa;
                x_is_a = 1'b0;
            end
            d   = ex - ey;
            sub = sx ^ sy;

            if (d > 25) begin
                // |y| < 0.25 ulp(x)：RNE 结果就是 x
                y = x_is_a ? a : b;
            end else begin
                xbig = {26'b0, sig_x} << d;
                ybig = {26'b0, sig_y};

                if (big == 50'h0) begin
                    y = 32'h00000000;       // 相消为零 -> +0（RN）
                end else begin
                    msb = msb50(big);
                    exp_res = ey + msb - 23;
                    if (msb >= 23) begin
                        shift = msb - 23;
                        q   = big >> shift;
                        rnd = big[shift - 1];
                        if (shift >= 2) begin
                            mask = (50'h1 << (shift - 1)) - 50'h1;
                            st = |(big & mask);
                        end else begin
                            st = 1'b0;
                        end
                        if (rnd && (st || q[0])) begin
                            q = inc25(q);           // q + 1（函数内联）
                            if (q[24]) begin        // 尾数进位
                                q = 25'h800000;
                                exp_res = exp_res + 1;
                            end
                        end
                    end else begin
                        q = big << (23 - msb);      // 精确，无需舍入
                    end

                    if (exp_res > 127) begin
                        y = {sx, 8'hFF, 23'h000000};    // 溢出 -> inf
                    end else if (exp_res >= -126) begin
                        efin = exp_res + 127;
                        y = {sx, efin, q[22:0]};
                    end else begin
                        // 次规格化结果：精确表示 M = big * 2^(ey+126)
                        mshift = ey + 126;
                        msub = (big << mshift);
                        y = {sx, 8'h00, msub};
                    end
                end
            end
        end
    end
endmodule

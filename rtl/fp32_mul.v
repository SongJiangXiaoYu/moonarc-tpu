// fp32_mul.v —— IEEE-754 单精度乘法（RNE 舍入，单次舍入）
//   语义 = numpy/IEEE float32 乘法（SSE 语义：NaN 输出带 s 符号位），含次规格化、INF/NaN。
//   expf/recip/rsqrt 定长迭代（ISA v0.2 2.1.2）的基础算子；黄金向量 = numpy float32。
module fp32_mul (
    input  [31:0] a,
    input  [31:0] b,
    output [31:0] y
);
    wire        sa = a[31], sb = b[31];
    wire [7:0]  ea = a[30:23], eb = b[30:23];
    wire [22:0] ma = a[22:0], mb = b[22:0];

    wire a_zero = (ea == 8'd0) && (ma == 23'd0);
    wire b_zero = (eb == 8'd0) && (mb == 23'd0);
    wire a_inf  = (ea == 8'hFF) && (ma == 23'd0);
    wire b_inf  = (eb == 8'hFF) && (mb == 23'd0);
    wire a_nan  = (ea == 8'hFF) && (ma != 23'd0);
    wire b_nan  = (eb == 8'hFF) && (mb != 23'd0);
    wire s = sa ^ sb;

    wire [23:0] fa = (ea == 8'd0) ? {1'b0, ma} : {1'b1, ma};
    wire [23:0] fb = (eb == 8'd0) ? {1'b0, mb} : {1'b1, mb};
    wire signed [9:0] ua = (ea == 8'd0) ? -10'sd126 : $signed({2'b0, ea}) - 10'sd127;
    wire signed [9:0] ub = (eb == 8'd0) ? -10'sd126 : $signed({2'b0, eb}) - 10'sd127;
    wire signed [10:0] ue = ua + ub;

    wire [47:0] prod = fa * fb;

    // 前导零计数（次规格化输入会有多位前导零）
    function [5:0] lzc48;
        input [47:0] v;
        integer i;
        begin
            lzc48 = 6'd48;
            for (i = 47; i >= 0; i = i - 1)
                if (v[i] && (lzc48 == 6'd48)) lzc48 = 47 - i;
        end
    endfunction
    wire [5:0] z = lzc48(prod);
    wire [47:0] pn = prod << z;                          // pn[47] = 1（prod!=0）
    wire signed [11:0] e_norm = ue + 12'sd1 - $signed({6'd0, z});   // value = (pn/2^47) x 2^e_norm

    // ---- 正常路径：23 位小数 + GRS，单次 RNE
    wire [22:0] m23 = pn[46:24];
    wire        g   = pn[23];
    wire        r   = pn[22];
    wire        stk = |pn[21:0];
    wire        rnd = g && (r || stk || m23[0]);
    wire [23:0] m24 = {1'b0, m23} + {23'd0, rnd};
    wire        carry = m24[23];
    wire [22:0] n_mant = carry ? 23'd0 : m24[22:0];
    wire signed [11:0] n_exp = carry ? (e_norm + 12'sd1) : e_norm;

    // ---- 次规格化路径（e_norm < -126）：单次 RNE
    // k = round(pn x 2^(e_norm+102))，右移位数 ss = -(e_norm+102)（>= 25）
    wire signed [11:0] ss = -12'sd102 - e_norm;
    wire        ss_big = (ss >= 12'sd64);          // 极端下溢：k 必为 0
    wire [5:0]  ss6 = ss_big ? 6'd0 : ss[5:0];
    wire [47:0] shifted = ss_big ? 48'd0 : (pn >> ss6);
    wire        s_stk = ss_big ? (|pn) : |(pn & ((48'd1 << (ss6 - 6'd1)) - 48'd1));   // g 位以下
    wire        s_g = ss_big ? 1'b0 :
                      (ss6 > 0) ? (((pn >> (ss6 - 6'd1)) & 48'd1) != 0) : 1'b0;
    wire        s_rnd = s_g && (s_stk || shifted[0]);
    wire [23:0] k24 = shifted[23:0] + {23'd0, s_rnd};
    wire        sub_becomes_norm = k24[23];
    wire [22:0] s_mant = sub_becomes_norm ? 23'd0 : k24[22:0];

    // ---- 装配
    wire        norm_ok = (e_norm >= -12'sd126);
    wire [7:0]  e_field = norm_ok ? (n_exp[7:0] + 8'd127) : 8'd0;

    wire        nan_invalid = (a_zero && b_inf) || (b_zero && a_inf);   // 0xINF：SSE 语义 -NaN
    wire        inf_out = a_inf || b_inf;
    wire [31:0] nan_pat_a = {a[31], 8'hFF, 1'b1, a[21:0]};   // NaN 位型传播 + quiet
    wire [31:0] nan_pat_b = {b[31], 8'hFF, 1'b1, b[21:0]};

    assign y = nan_invalid ? {1'b1, 8'hFF, 23'h400000} :
               a_nan ? nan_pat_a :
               b_nan ? nan_pat_b :
               inf_out ? {s, 8'hFF, 23'd0} :
               (a_zero || b_zero) ? {s, 31'd0} :
               (n_exp >= 12'sd128) ? {s, 8'hFF, 23'd0} :          // 上溢
               norm_ok ? {s, e_field, n_mant} :
               {s, 8'd0, s_mant};                                  // 次规格化
endmodule

// fp32_exp.v —— FP32 指数（ISA v0.2 2.1.2 expf 定义，8 级流水，1 元素/拍）
//   级间全寄存（每级 = mul+add 组合链）：
//   S0 捕获(x,n,特例) -> S1 r=x-n*ln2c -> S2..S5 Horner(c5..c1) -> S6 P=u*r+1
//   -> S7 y=expscale(P,n)。特例随流水携带，S7 直接出固定结果。
module fp32_exp (
    input         clk,
    input         rst,
    input         vin,
    input  [31:0] x,
    output        vout,
    output [31:0] y
);
    localparam [31:0] INVLN2 = 32'h3FB8AA3B, LN2C = 32'h3F317218;
    localparam [31:0] C5 = 32'h3C088889, C4 = 32'h3D2AAAAB, C3 = 32'h3E2AAAAB;
    localparam [31:0] C2 = 32'h3F000000, C1 = 32'h3F800000;

    reg [7:0]  v;
    reg [31:0] xs [0:7];        // 原始 x（S1 需要）
    reg [31:0] ns [0:7];        // n（S7 需要）
    reg        spc [0:7];
    reg [31:0] spcy [0:7];
    reg [31:0] r_s [1:7];       // r 流水
    reg [31:0] u_s [2:6];       // Horner 中间值
    reg [31:0] P_s [7:7];

    integer k;

    // ---- S0 组合：n_i 与特例结果
    wire [31:0] m1;
    fp32_mul mul_s1 (.a(x), .b(INVLN2), .y(m1));
    wire [31:0] n_i;
    fp32_f2i f2i_s1 (.x(m1), .n(n_i));
    wire x_is_nan = (x[30:23] == 8'hFF) && (x[22:0] != 23'd0);
    wire x_is_inf = (x[30:23] == 8'hFF) && (x[22:0] == 23'd0);
    wire [31:0] spc_y0 = x_is_nan ? 32'h7FC00000 :
                         x_is_inf ? (x[31] ? 32'h00000000 : 32'h7F800000) : 32'h0;

    // ---- S1 组合：r = x - n*ln2c（基于 xs[0]/ns[0]）
    wire [31:0] nf, m2, r_v;
    fp32_i2f i2f_s1 (.n(ns[0]), .y(nf));
    fp32_mul mul_s2 (.a(nf), .b(LN2C), .y(m2));
    fp32_add add_s2 (.a(xs[0]), .b({~m2[31], m2[30:0]}), .y(r_v));

    // ---- S2..S6 组合：Horner（u_s[k] 在级 k 消费）
    wire [31:0] t2, u2v, t3, u3v, t4, u4v, t5, u5v, t6, Pv;
    fp32_mul hm2 (.a(C5),    .b(r_s[2]), .y(t2));   fp32_add ha2 (.a(t2), .b(C4), .y(u2v));
    fp32_mul hm3 (.a(u_s[2]), .b(r_s[3]), .y(t3));   fp32_add ha3 (.a(t3), .b(C3), .y(u3v));
    fp32_mul hm4 (.a(u_s[3]), .b(r_s[4]), .y(t4));   fp32_add ha4 (.a(t4), .b(C2), .y(u4v));
    fp32_mul hm5 (.a(u_s[4]), .b(r_s[5]), .y(t5));   fp32_add ha5 (.a(t5), .b(C1), .y(u5v));
    fp32_mul hm6 (.a(u_s[5]), .b(r_s[6]), .y(t6));   fp32_add ha6 (.a(t6), .b(32'h3F800000), .y(Pv));

    // ---- S7 组合：expscale(P, n)
    wire [31:0] y_s;
    fp32_scale2 sc (.y(u_s[6]), .n($signed(ns[7][12:0])), .out(y_s));

    assign vout = v[7];
    assign y = spc[7] ? spcy[7] : y_s;

    always @(posedge clk) begin
        if (rst) begin
            v <= 8'd0;
            for (k = 0; k < 8; k = k + 1) begin
                xs[k] <= 32'h0; ns[k] <= 32'h0; spc[k] <= 1'b0; spcy[k] <= 32'h0;
            end
            for (k = 1; k < 8; k = k + 1) r_s[k] <= 32'h0;
            for (k = 2; k < 7; k = k + 1) u_s[k] <= 32'h0;
        end else begin
            v <= {v[6:0], vin};
            // S0 捕获
            xs[0] <= x;
            ns[0] <= n_i;
            spc[0] <= x_is_nan || x_is_inf;
            spcy[0] <= spc_y0;
            // 级间推进
            for (k = 0; k < 7; k = k + 1) begin
                xs[k+1] <= xs[k]; ns[k+1] <= ns[k];
                spc[k+1] <= spc[k]; spcy[k+1] <= spcy[k];
            end
            r_s[1] <= r_v;                          // S1 产物
            for (k = 1; k < 7; k = k + 1) r_s[k+1] <= r_s[k];
            u_s[2] <= u2v;                          // S2 产物
            u_s[3] <= u3v;
            u_s[4] <= u4v;
            u_s[5] <= u5v;
            u_s[6] <= Pv;                           // S6 产物（P）
        end
    end
endmodule

// fp32_f2i：FP32 -> int32 RNE（ties-to-even）+ 钳位 ±2048
module fp32_f2i (
    input  [31:0] x,
    output [31:0] n
);
    wire s = x[31];
    wire [7:0] e = x[30:23];
    wire [22:0] m = x[22:0];
    wire is_nan = (e == 8'hFF) && (m != 23'd0);
    wire is_inf = (e == 8'hFF) && (m == 23'd0);
    wire is_zero = (e == 8'd0) && (m == 23'd0);
    wire signed [9:0] E = (e == 8'd0) ? -10'sd126 : $signed({2'b0, e}) - 10'sd127;
    wire [23:0] f = (e == 8'd0) ? {1'b0, m} : {1'b1, m};

    wire big = (E >= 10'sd12) || is_inf;            // |x| >= 4096 -> 钳位
    wire tiny = (E <= -10'sd2);                      // |x| < 0.5 -> 0
    wire [5:0] sh6 = (E <= 10'sd11) ? (6'd23 - E[5:0]) : 6'd0;   // E=-1 -> 24
    wire [23:0] shifted = f >> sh6;
    wire g = (sh6 > 0) ? (((f >> (sh6 - 6'd1)) & 24'd1) != 0) : 1'b0;
    wire stk = (sh6 > 1) ? (|(f & ((24'd1 << (sh6 - 6'd1)) - 24'd1))) : 1'b0;
    wire rnd = g && (stk || shifted[0]);
    wire [24:0] iv = {1'b0, shifted} + {24'd0, rnd};

    wire [12:0] mag = big ? 13'd2048 : tiny ? 13'd0 : iv[12:0];
    wire [12:0] magc = (mag > 13'd2048) ? 13'd2048 : mag;

    assign n = is_nan ? 32'd0 :
               (s && big) ? 32'hFFFFF800 :
               big ? 32'd2048 :
               s ? (32'h0 - {19'd0, magc}) : {19'd0, magc};
endmodule

// fp32_i2f：int（|n|<=2048，32bit 补码）-> FP32（精确）
module fp32_i2f (
    input  [31:0] n,
    output [31:0] y
);
    wire s = n[31];
    wire [31:0] a = s ? (~n + 32'd1) : n;
    wire [11:0] av = a[11:0];
    wire [3:0] lz = av[11] ? 4'd0 : av[10] ? 4'd1 : av[9] ? 4'd2 : av[8] ? 4'd3 :
                   av[7] ? 4'd4 : av[6] ? 4'd5 : av[5] ? 4'd6 : av[4] ? 4'd7 :
                   av[3] ? 4'd8 : av[2] ? 4'd9 : av[1] ? 4'd10 :
                   av[0] ? 4'd11 : 4'd12;
    wire [11:0] norm = av << lz;
    wire [7:0]  e = 8'd127 + 8'd11 - {4'd0, lz};
    wire [22:0] m = {norm[10:0], 12'd0};
    assign y = (a == 32'd0) ? {s, 31'd0} : {s, e, m};
endmodule

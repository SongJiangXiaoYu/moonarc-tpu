// mtx_array.v —— Moonarc v0.3 输出驻留脉动 MAC 阵列（ISA 语义逐 bit 不变，纯换实现）
//
// 结构（ISA 70 行预授权的「脉动阵列 v0.2 优化项」）：
//   ROWS x 8 个 lane（ASIC 满配 ROWS=8 = 8x8 全阵列；FPGA 演示 ROWS=2）。
//   lane(r,j) 常驻 4 组 FP32 累加器 acc[d][g] = C[d][g*ROWS+r][j]（C 状态常驻，不经 RF 搬运）。
//   TMMACC：输出驻留 —— 每拍 k 广播 A[i][k]（按 r）与 B[k][j]（按 j），
//   lane 乘加进自身累加器；k=0..7 固定顺序逐个 FP32 RNE 加（ISA 2.1 契约，逐 bit 不变）。
//   乘加两级流水：乘(k) 与 加(k-1) 同拍并行，波间自然重叠。
//   TADD：lane 内 FP8->FP32 精确解码 + fp32_add + fp32_to_fp8 RNE 回写。
//   TCONV：lane 内 fp32_to_fp8（acc -> T tile）。
//   TZERO：清 acc[d][*] 全组。
//
// 节拍（busy 非 IDLE 拍数；W = 8/ROWS）：
//   TMMACC = 8W+2（ROWS=8 -> 10 拍，v0.1 为 512 拍 = 51x）
//   TADD   = W+3（ROWS=8 -> 4 拍，v0.1 为 66 拍）
//   TCONV  = W+3（ROWS=8 -> 4 拍，v0.1 为 64 拍）
//   TZERO  = 3 拍
//   （节拍为实现口径：只许收紧不许放宽；语义与 done 时序见 docs/ISA 2.1）
module mtx_array #(
    parameter ROWS = 8            // 1/2/4/8：每拍同时处理的输出行数
) (
    input             clk,
    input             rst,
    input             start,        // 1 拍脉冲
    input      [1:0]  op,           // 0=TMMACC 1=TADD 2=TCONV 3=TZERO
    input      [2:0]  ta_idx,       // T 源 A（TMMACC/TADD）
    input      [2:0]  tb_idx,       // T 源 B（TMMACC/TADD）
    input      [1:0]  c_idx,        // C 组（TMMACC: d / TZERO: d / TCONV: s）
    input      [2:0]  tdst_idx,     // T 目的（TADD/TCONV）
    // tile 读口（tensor_rf 同步读，1 拍）
    output     [2:0]   ra_idx,
    input      [511:0] ra_tile,
    output     [2:0]   rb_idx,
    input      [511:0] rb_tile,
    // tile 写口（TADD/TCONV 结果）
    output reg         tw_we,
    output reg  [2:0]  tw_idx,
    output reg [511:0] tw_tile,
    output reg        busy,
    output reg        done,
    // C[cs][0][0] 标量读口（v0.2 TSCAL）
    input      [1:0]  cs_sel,
    output     [31:0] c_scalar
);
    localparam WAVES = 8 / ROWS;
    localparam OP_MAC = 2'd0, OP_ADD = 2'd1, OP_CONV = 2'd2, OP_ZERO = 2'd3;

    // ------------------------------------------------------------ 控制寄存器
    localparam A_IDLE = 3'd0, A_RD = 3'd1, A_MAC = 3'd2,
               A_ADD = 3'd3, A_CONV = 3'd4, A_ZERO = 3'd5,
               A_WB = 3'd6, A_FIN = 3'd7;
    reg [2:0]  st;
    reg [1:0]  op_q;
    reg [2:0]  ta_q, tb_q, td_q;
    reg [1:0]  c_q;
    reg [6:0]  mcnt;          // MAC 乘法节拍 0..8W-1（{g,k} 线性，k=mcnt[2:0]）
    reg [3:0]  gcnt;          // ADD/CONV 波计数
    reg        v_prod;        // 乘积级有效（MAC 流水）
    reg [3:0]  g_prod;
    reg        v_add;         // 加法级有效（ADD 流水）
    reg [3:0]  g_add;

    assign ra_idx = ta_q;
    assign rb_idx = tb_q;

    wire [2:0] g_now = mcnt[5:3];
    wire [2:0] k_now = mcnt[2:0];
    wire [6:0] mlast = 8*WAVES - 1;

    // ------------------------------------------------------------ lane 互联线
    // 广播线按 r/j 索引（每线 8bit x 8 头/列）；TADD 操作数按 lane 索引（512bit）
    wire [ROWS*8-1:0] lane_a8;      // 各 r 的 A[i][k]（MAC 广播，lane 取 [r*8]）
    wire [63:0]       lane_b8;      // 各 j 的 B[k][j]（MAC 广播，lane 取 [j*8]）
    wire [511:0]      add_a8, add_b8;   // TADD 操作数（波 g：元素 (g*ROWS+r, j)）
    wire [31:0] lane_prod [0:ROWS*8-1]; // 乘积（组合）
    wire [31:0] lane_sum  [0:ROWS*8-1]; // 累加结果（组合）
    wire [31:0] lane_fa   [0:ROWS*8-1]; // TADD 解码 A
    wire [31:0] lane_fb   [0:ROWS*8-1]; // TADD 解码 B
    wire [31:0] lane_asum [0:ROWS*8-1]; // TADD 和（组合）
    wire [7:0]  lane_cvt  [0:ROWS*8-1]; // FP32->FP8（组合，源由 op 决定）

    genvar r, j;
    generate
        for (r = 0; r < ROWS; r = r + 1) begin : g_a
            assign lane_a8[r*8 +: 8] = ra_tile[(((g_now*ROWS + r)*8 + k_now)*8) +: 8];
            for (j = 0; j < 8; j = j + 1) begin : g_ab
                assign add_a8[(r*8+j)*8 +: 8] = ra_tile[(((gcnt*ROWS + r)*8 + j)*8) +: 8];
                assign add_b8[(r*8+j)*8 +: 8] = rb_tile[(((gcnt*ROWS + r)*8 + j)*8) +: 8];
            end
        end
        for (j = 0; j < 8; j = j + 1) begin : g_b
            assign lane_b8[j*8 +: 8] = rb_tile[(((k_now*8 + j)*8)) +: 8];
        end
    endgenerate

    // ------------------------------------------------------------ lane 实例
    //   C[cs][0][0] 标量读口（TSCAL 用）：lane(r=0,j=0) 的 acc[cs*WAVES + 0]
    wire [31:0] acc_bank [0:3];
    generate
        for (r = 0; r < ROWS; r = r + 1) begin : g_row
            for (j = 0; j < 8; j = j + 1) begin : g_col
                localparam integer L = r*8 + j;

                reg [31:0] acc [0:4*WAVES-1];     // acc[d*WAVES+g] = C[d][g*ROWS+r][j]
                reg [31:0] prod_r;
                reg [31:0] add_r;

                // TMMACC：乘（精确）+ 累加（k 顺序由流水节拍保证）
                fp8_e4m3_mul u_mul (.a(lane_a8[r*8 +: 8]), .b(lane_b8[j*8 +: 8]),
                                    .p(lane_prod[L]));
                fp32_add     u_accadd (.a(acc[c_q*WAVES + g_prod]), .b(prod_r),
                                       .y(lane_sum[L]));
                // TADD：解码 + 加
                fp8_to_fp32  u_deca (.x(add_a8[L*8 +: 8]), .y(lane_fa[L]));
                fp8_to_fp32  u_decb (.x(add_b8[L*8 +: 8]), .y(lane_fb[L]));
                fp32_add     u_addadd (.a(lane_fa[L]), .b(lane_fb[L]), .y(lane_asum[L]));
                // 转换：TCONV 源 = acc；TADD 源 = add_r
                wire [31:0] cvt_src = (op_q == OP_CONV) ? acc[c_q*WAVES + gcnt[2:0]]
                                                        : add_r;
                fp32_to_fp8  u_cvt (.x(cvt_src), .y(lane_cvt[L]));

                integer gi;
                always @(posedge clk) begin
                    if (rst) begin
                        for (gi = 0; gi < 4*WAVES; gi = gi + 1)
                            acc[gi] <= 32'h00000000;      // 确定性复位（契约）
                        prod_r <= 32'h0;
                        add_r  <= 32'h0;
                    end else begin
                        if (st == A_MAC) prod_r <= lane_prod[L];           // 乘积级
                        if (v_prod)      acc[c_q*WAVES + g_prod] <= lane_sum[L]; // 加法级
                        if (st == A_ZERO)
                            for (gi = 0; gi < WAVES; gi = gi + 1)
                                acc[c_q*WAVES + gi] <= 32'h00000000;
                        if (st == A_ADD) add_r <= lane_asum[L];            // TADD 加法级
                    end
                end
            end
        end
    endgenerate

    // C[cs][0][0] 常量索引取数（Verilog-2001 分层引用须常量下标）
    assign acc_bank[0] = g_row[0].g_col[0].acc[0*WAVES];
    assign acc_bank[1] = g_row[0].g_col[0].acc[1*WAVES];
    assign acc_bank[2] = g_row[0].g_col[0].acc[2*WAVES];
    assign acc_bank[3] = g_row[0].g_col[0].acc[3*WAVES];
    assign c_scalar = acc_bank[cs_sel];

    // ------------------------------------------------------------ 主控 FSM（唯一驱动 tw_tile）
    integer rr, jj, eaddr;
    always @(posedge clk) begin
        if (rst) begin
            st <= A_IDLE; busy <= 1'b0; done <= 1'b0;
            tw_we <= 1'b0; tw_idx <= 3'd0; tw_tile <= 512'h0;
            mcnt <= 7'd0; gcnt <= 4'd0;
            v_prod <= 1'b0; g_prod <= 4'd0;
            v_add <= 1'b0; g_add <= 4'd0;
            op_q <= 2'd0; ta_q <= 3'd0; tb_q <= 3'd0; td_q <= 3'd0; c_q <= 2'd0;
        end else begin
            done <= 1'b0;
            tw_we <= 1'b0;
            v_prod <= 1'b0;
            v_add <= 1'b0;

            // 结果组装（单驱动）：TCONV 同拍捕获；TADD 延一拍（v_add 拍捕获）
            if (st == A_CONV) begin
                for (rr = 0; rr < ROWS; rr = rr + 1)
                    for (jj = 0; jj < 8; jj = jj + 1) begin
                        eaddr = ((gcnt*ROWS + rr)*8 + jj)*8;
                        tw_tile[eaddr +: 8] <= lane_cvt[rr*8 + jj];
                    end
            end
            if (v_add && (op_q == OP_ADD)) begin
                for (rr = 0; rr < ROWS; rr = rr + 1)
                    for (jj = 0; jj < 8; jj = jj + 1) begin
                        eaddr = ((g_add*ROWS + rr)*8 + jj)*8;
                        tw_tile[eaddr +: 8] <= lane_cvt[rr*8 + jj];
                    end
            end

            case (st)
                A_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        op_q <= op; ta_q <= ta_idx; tb_q <= tb_idx;
                        td_q <= tdst_idx; c_q <= c_idx;
                        busy <= 1'b1;
                        st <= A_RD;
                    end
                end

                A_RD: begin                       // tile 同步读取拍
                    case (op_q)
                        OP_MAC:  begin mcnt <= 7'd0; st <= A_MAC; end
                        OP_ADD:  begin gcnt <= 4'd0; st <= A_ADD; end
                        OP_CONV: begin gcnt <= 4'd0; st <= A_CONV; end
                        default: st <= A_ZERO;
                    endcase
                end

                A_MAC: begin                      // 每拍 (g,k)：乘 + 上拍积累加
                    v_prod <= 1'b1;
                    g_prod <= {1'b0, g_now};
                    if (mcnt == mlast) st <= A_FIN;
                    else mcnt <= mcnt + 7'd1;
                end

                A_ADD: begin                      // 每拍 (g)：加 + 上拍转换捕获
                    v_add <= 1'b1;
                    g_add <= gcnt;
                    if (gcnt == WAVES-1) st <= A_WB;
                    else gcnt <= gcnt + 4'd1;
                end

                A_CONV: begin                     // 每拍 (g)：转换捕获
                    if (gcnt == WAVES-1) st <= A_WB;
                    else gcnt <= gcnt + 4'd1;
                end

                A_ZERO: st <= A_FIN;

                A_WB: begin                       // 整 tile 写回 t_rf
                    tw_we <= 1'b1;
                    tw_idx <= td_q;
                    st <= A_FIN;
                end

                A_FIN: begin
                    st <= A_IDLE;
                    done <= 1'b1;
                end

                default: st <= A_IDLE;
            endcase
        end
    end
endmodule

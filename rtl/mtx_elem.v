// mtx_elem.v —— Moonarc v0.2 元素级指令执行引擎（共享单元，ISA 2.1.3 语义逐 bit）
//   OP_TEWMUL  : T[d][e] = FP8_RNE(T[a][e] * T[b][e])（精确积 + RNE）
//   OP_TSCAL   : T[d][e] = FP8_RNE(T[a][e] * C[cs][0][0])
//   OP_TRMSNORM: 逐行 m=RNE(sum_j sq, j=0..7) -> RNE(m*1/8) -> g=rsqrt(m) -> T[d]=FP8_RNE(x*g)
//   OP_TSOFTMAX: 逐行 M=max -> e_j=expf(x_j-M) -> S=RNE(sum e_j) -> q=recip(S) -> FP8_RNE(e_j*q)
//   （NaN 行 -> 全 0x7F；rsqrt(0)=INF 使全零行 -> 全 0x7F，均由算子语义自然产生）
module mtx_elem (
    input             clk,
    input             rst,
    input             start,
    input      [2:0]  op,           // 0=TEWMUL 1=TSCAL 2=TRMSNORM 3=TSOFTMAX 4=TSILU
    input      [2:0]  ta_idx,
    input      [2:0]  tb_idx,
    input      [2:0]  tdst_idx,
    input      [1:0]  cs_idx,
    input      [31:0] c_scalar,     // C[cs][0][0]（阵列 lane(0,0) 暴露；start 拍采样）
    output reg [2:0]   ra_idx,
    input      [511:0] ra_tile,
    output reg [2:0]   rb_idx,
    input      [511:0] rb_tile,
    output reg         tw_we,
    output reg  [2:0]  tw_idx,
    output reg [511:0] tw_tile,
    output reg        busy,
    output reg        done
);
    localparam OP_MUL = 3'd0, OP_SCAL = 3'd1, OP_RMS = 3'd2, OP_SM = 3'd3,
               OP_SILU = 3'd4;
    localparam E_IDLE = 5'd0, E_RD = 5'd1, E_MUL = 5'd2, E_SCAL = 5'd3,
               E_SQ = 5'd4, E_MEAN = 5'd5, E_RSWAIT = 5'd6, E_SCALE = 5'd7,
               E_MAX = 5'd8, E_SUBEXP = 5'd9, E_EXPWAIT = 5'd10,
               E_SUM = 5'd11, E_RCWAIT = 5'd12, E_SMSCALE = 5'd13,
               E_WB = 5'd14, E_FIN = 5'd15,
               E_SILU_F = 5'd16, E_SILU_W = 5'd17,
               E_SILU_E = 5'd18, E_SILU_R = 5'd19, E_SILU_W2 = 5'd20,
               E_LATCH = 5'd21;

    reg [4:0]  st;
    reg [2:0]  op_q;
    reg [2:0]  td_q;
    reg [5:0]  e;                   // 元素计数 0..63（{row, col}）
    reg [511:0] a_lat, b_lat;
    reg [31:0] acc_r;
    reg [31:0] g_r, q_r;
    reg [7:0]  M8_r;
    reg [31:0] e_buf [0:7];
    reg [3:0]  cap;
    reg [31:0] c_sc_q;               // c_scalar start 拍采样（instr 总线接受后不保持）

    wire [2:0] row = e[5:3];
    wire [2:0] col = e[2:0];
    wire [7:0] a8 = a_lat[e*8 +: 8];
    wire [7:0] b8 = b_lat[e*8 +: 8];

    // ---------------- 引擎接线
    wire [31:0] dec_a, dec_m;
    fp8_to_fp32 d_a (.x(a8), .y(dec_a));
    fp8_to_fp32 d_m (.x(M8_r), .y(dec_m));

    wire [31:0] mul_exact;                               // TEWMUL：精确积
    fp8_e4m3_mul m_ex (.a(a8), .b(b8), .p(mul_exact));

    wire [31:0] mul_scal;
    fp32_mul m_sc (.a(dec_a), .b(c_sc_q), .y(mul_scal));

    wire [31:0] sq_p;                                    // 平方精确积
    fp8_e4m3_mul m_sq (.a(a8), .b(a8), .p(sq_p));
    wire [31:0] sum_r;
    fp32_add a_sq (.a(acc_r), .b(sq_p), .y(sum_r));
    wire [31:0] mean_v;
    fp32_scale2 sc_m (.y(acc_r), .n(-13'sd3), .out(mean_v));
    wire [31:0] s_one;                                   // TSILU: e_j + 1
    fp32_add a_one (.a(e_buf[col]), .b(32'h3F800000), .y(s_one));

    reg  rs_start, rc_start;
    wire rs_done, rc_done;
    wire [31:0] rs_y, rc_y;
    fp32_rsqrt u_rs (.clk(clk), .rst(rst), .start(rs_start), .x(mean_v),
                     .y_out(rs_y), .busy(), .done(rs_done));
    fp32_recip u_rc (.clk(clk), .rst(rst), .start(rc_start),
                     .x((op_q == OP_SILU) ? s_one : acc_r),
                     .y_out(rc_y), .busy(), .done(rc_done));

    wire [31:0] sub_v;                                   // x - M（M8_r 组合解码）
    fp32_add a_sub (.a(dec_a), .b({~dec_m[31], dec_m[30:0]}), .y(sub_v));
    reg        exp_in_v_r;
    wire       exp_feed = (st == E_SUBEXP) || (st == E_SILU_F);  // 同拍组合喂入
    wire [31:0] exp_x = (st == E_SILU_F) ? {~dec_a[31], dec_a[30:0]} : sub_v;
    wire       exp_out_v;
    wire [31:0] exp_y;
    fp32_exp u_ex (.clk(clk), .rst(rst), .vin(exp_feed), .x(exp_x),
                   .vout(exp_out_v), .y(exp_y));

    wire [31:0] sum_e;
    fp32_add a_sum (.a(acc_r), .b(e_buf[col]), .y(sum_e));

    wire [31:0] sm_mul, rms_mul, sil_mul;
    fp32_mul m_sm  (.a(e_buf[col]), .b(q_r), .y(sm_mul));
    fp32_mul m_rms (.a(dec_a), .b(g_r), .y(rms_mul));
    fp32_mul m_sil (.a(dec_a), .b(q_r), .y(sil_mul));    // TSILU: x * q

    wire [7:0] out_mul, out_scal, out_rms, out_sm;
    fp32_to_fp8 c_mul  (.x(mul_exact), .y(out_mul));
    fp32_to_fp8 c_scal (.x(mul_scal),  .y(out_scal));
    fp32_to_fp8 c_rms  (.x(rms_mul),   .y(out_rms));
    fp32_to_fp8 c_sm   (.x((op_q == OP_SILU) ? sil_mul : sm_mul), .y(out_sm));

    // FP8 值比较（符号-幅值，NaN 由调用方先行判定）
    function fp8_gt;
        input [7:0] a, b;
        reg sa, sb;
        reg [6:0] ma, mb;
        begin
            sa = a[7]; sb = b[7];
            ma = a[6:0]; mb = b[6:0];
            fp8_gt = (!sa && sb) ? 1'b1 :
                     (sa && !sb) ? 1'b0 :
                     (!sa && !sb) ? (ma > mb) : (ma < mb);
        end
    endfunction

    wire a_is_nan = (a8[6:3] == 4'hF) && (a8[2:0] == 3'h7);

    integer k;
    always @(posedge clk) begin
        if (rst) begin
            st <= E_IDLE; busy <= 1'b0; done <= 1'b0;
            tw_we <= 1'b0; tw_idx <= 3'd0; tw_tile <= 512'h0;
            e <= 6'd0; acc_r <= 32'h0; g_r <= 32'h0; q_r <= 32'h0;
            M8_r <= 8'h0; cap <= 4'd0;
            rs_start <= 1'b0; rc_start <= 1'b0; exp_in_v_r <= 1'b0;
            op_q <= 2'd0; td_q <= 3'd0;
            ra_idx <= 3'd0; rb_idx <= 3'd0;
            a_lat <= 512'h0; b_lat <= 512'h0;
            for (k = 0; k < 8; k = k + 1) e_buf[k] <= 32'h0;
        end else begin
            done <= 1'b0;
            tw_we <= 1'b0;
            rs_start <= 1'b0;
            rc_start <= 1'b0;
            exp_in_v_r <= 1'b0;

            case (st)
                E_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        op_q <= op; td_q <= tdst_idx;
                        ra_idx <= ta_idx; rb_idx <= tb_idx;
                        c_sc_q <= c_scalar;             // 标量采样（此后 c_scalar 可变）
                        st <= E_RD;
                    end
                end

                E_RD: begin
                    // 同步 RF 读等待拍：地址已在 start 拍给出，本拍 RF 锁存，
                    // 下一拍（E_LATCH）ra_tile/rb_tile 才是本指令数据（勿在本拍采样！）
                    st <= E_LATCH;
                end

                E_LATCH: begin
                    a_lat <= ra_tile;
                    b_lat <= rb_tile;
                    e <= 6'd0;
                    case (op_q)
                        OP_MUL:  st <= E_MUL;
                        OP_SCAL: st <= E_SCAL;
                        OP_RMS:  begin acc_r <= 32'h0; st <= E_SQ; end
                        OP_SILU: st <= E_SILU_F;
                        default: begin M8_r <= 8'h00; st <= E_MAX; end
                    endcase
                end

                E_MUL: begin
                    tw_tile[e*8 +: 8] <= out_mul;
                    if (e == 6'd63) st <= E_WB;
                    else e <= e + 6'd1;
                end

                E_SCAL: begin
                    tw_tile[e*8 +: 8] <= out_scal;
                    if (e == 6'd63) st <= E_WB;
                    else e <= e + 6'd1;
                end

                // ---------------- TRMSNORM
                E_SQ: begin
                    acc_r <= sum_r;                    // j=0..7 顺序累加
                    if (col == 3'd7) st <= E_MEAN;
                    else e <= e + 6'd1;
                end
                E_MEAN: begin
                    rs_start <= 1'b1;                  // x = mean_v（组合）
                    st <= E_RSWAIT;
                end
                E_RSWAIT: begin
                    if (rs_done) begin
                        g_r <= rs_y;
                        e <= {row, 3'd0};              // 回行首缩放
                        st <= E_SCALE;
                    end
                end
                E_SCALE: begin
                    tw_tile[e*8 +: 8] <= out_rms;
                    if (col == 3'd7) begin
                        if (row == 3'd7) st <= E_WB;
                        else begin
                            e <= {row + 3'd1, 3'd0};
                            acc_r <= 32'h0;
                            st <= E_SQ;
                        end
                    end else e <= e + 6'd1;
                end

                // ---------------- TSOFTMAX
                E_MAX: begin
                    if (a_is_nan) begin                // NaN 行 -> 全 0x7F
                        for (k = 0; k < 8; k = k + 1)
                            tw_tile[{row, k[2:0]}*8 +: 8] <= 8'h7F;
                        if (row == 3'd7) st <= E_WB;
                        else e <= {row + 3'd1, 3'd0};
                    end else begin
                        if (col == 3'd0) M8_r <= a8;
                        else if (fp8_gt(a8, M8_r)) M8_r <= a8;
                        if (col == 3'd7) begin
                            e <= {row, 3'd0};
                            st <= E_SUBEXP;
                        end else e <= e + 6'd1;
                    end
                end
                E_SUBEXP: begin
                    // exp 流水由 exp_feed（st==E_SUBEXP）组合喂入，r = x-M 组合
                    if (col == 3'd7) begin
                        e <= {row, 3'd0};
                        cap <= 4'd0;
                        st <= E_EXPWAIT;
                    end else e <= e + 6'd1;
                end
                E_EXPWAIT: begin
                    if (exp_out_v) begin
                        e_buf[cap[2:0]] <= exp_y;
                        if (cap == 4'd7) begin
                            e <= {row, 3'd0};
                            st <= E_SUM;
                        end else cap <= cap + 4'd1;
                    end
                end
                E_SUM: begin
                    if (col == 3'd0) acc_r <= e_buf[0];
                    else acc_r <= sum_e;
                    if (col == 3'd7) begin
                        // acc_r 在本拍末含 S；下一拍启动 recip（.x(acc_r) 稳定）
                        st <= E_RCWAIT;
                        cap <= 4'd1;                   // 复用为 recip 启动拍标志
                    end else e <= e + 6'd1;
                end
                E_RCWAIT: begin
                    if (cap == 4'd1) begin
                        rc_start <= 1'b1;              // S 已在 acc_r
                        cap <= 4'd0;
                    end else if (rc_done) begin
                        q_r <= rc_y;
                        e <= {row, 3'd0};
                        st <= E_SMSCALE;
                    end
                end
                E_SMSCALE: begin
                    tw_tile[e*8 +: 8] <= out_sm;
                    if (col == 3'd7) begin
                        if (row == 3'd7) st <= E_WB;
                        else begin
                            e <= {row + 3'd1, 3'd0};
                            M8_r <= 8'h00;
                            st <= E_MAX;
                        end
                    end else e <= e + 6'd1;
                end

                // ---------------- TSILU（v0.3，CR-2026-002）
                // 逐行：喂 expf(-x) x8 -> 收 e_buf -> 逐元 s=e+1 -> recip -> x*q -> RNE
                E_SILU_F: begin
                    if (col == 3'd7) begin
                        e <= {row, 3'd0};
                        cap <= 4'd0;
                        st <= E_SILU_W;
                    end else e <= e + 6'd1;
                end
                E_SILU_W: begin
                    if (exp_out_v) begin
                        e_buf[cap[2:0]] <= exp_y;
                        if (cap == 4'd7) begin
                            e <= {row, 3'd0};
                            st <= E_SILU_E;
                        end else cap <= cap + 4'd1;
                    end
                end
                E_SILU_E: begin
                    rc_start <= 1'b1;                  // x = s_one（e_buf[col]+1）
                    st <= E_SILU_R;
                end
                E_SILU_R: begin
                    if (rc_done) begin
                        q_r <= rc_y;
                        st <= E_SILU_W2;
                    end
                end
                E_SILU_W2: begin
                    tw_tile[e*8 +: 8] <= out_sm;       // cvt(x*q_r)
                    if (col == 3'd7) begin
                        if (row == 3'd7) st <= E_WB;
                        else begin
                            e <= {row + 3'd1, 3'd0};
                            st <= E_SILU_F;
                        end
                    end else begin
                        e <= e + 6'd1;
                        st <= E_SILU_E;
                    end
                end

                E_WB: begin
                    tw_we <= 1'b1;
                    tw_idx <= td_q;
                    st <= E_FIN;
                end

                E_FIN: begin
                    st <= E_IDLE;
                    done <= 1'b1;
                end

                default: st <= E_IDLE;
            endcase
        end
    end
endmodule

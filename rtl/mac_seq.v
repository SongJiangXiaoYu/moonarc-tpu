// mac_seq.v —— 顺序 MAC 引擎（v0.1.1 流水化：发射/计算两级，吞吐仍每周期 1 次 MAC）
//   C[d] += T[a] x T[b]，8x8x8：输出元素 (i,j) 按 k=0..7 固定顺序
//   acc = FP32_RNE(C[d][i][j] + p0) ... 逐个累加，共 64x8 = 512 个 MAC 周期。
//   乘积由 fp8_e4m3_mul 精确到 FP32，累加由 fp32_add RNE，与 ISA 2.1 节一致。
//
// v0.1.1 时序修复（G1 综合定位：关键路径 = RF 读 mux 链 + 乘/加组合云串接）：
//   tensor_rf 读口已寄存器化（1 拍同步读），本模块拆两级对齐：
//   * 发射级（issue）：给出 ta/tb/ca 读地址；start 拍预发射元素 0，
//     此后每个 busy 拍发射下一个元素 —— busy 恰好 512 拍（外部契约不变）。
//   * 计算级（compute）：消费同步读回的数据做 mul+add+累加/写回。
//   * done 在最后一次写回落盘拍拉起（与 v0.1 一致）。
module mac_seq (
    input             clk,
    input             rst,
    input             start,
    input      [2:0]  ta_idx,
    input      [2:0]  tb_idx,
    input      [1:0]  cd_idx,
    input      [7:0]  ta_data,
    input      [7:0]  tb_data,
    input      [31:0] c_rdata,
    output     [5:0]  ta_addr,
    output     [5:0]  tb_addr,
    output     [5:0]  ca_raddr,   // 发射级 C 读地址（k==0 取累加初值用）
    output     [5:0]  c_addr,     // 计算级 C 地址（写回用）
    output            c_we,
    output     [31:0] c_wdata,
    output reg        busy,
    output reg        done
);
    // 发射计数（线性 0..511，k 最快、j 次之、i 最慢）
    reg  [9:0] icnt;
    reg  [9:0] ccnt;          // 计算级元素号（icnt 延迟 1 拍）
    reg        v_c;           // 计算级有效
    reg [31:0] acc;
    // 写回级（compute 之后再切一刀：加法器 -> RF 写 mux 也拆开）
    reg        v_w;           // 写回级有效
    reg        we_w;          // 写回级写使能（k==7 延迟）
    reg  [5:0] waddr_w;       // 写回级 C 地址
    reg [31:0] wdata_w;       // 写回级数据
    wire [31:0] prod, sum;
    wire [31:0] acc_in;

    wire [2:0] i_w = icnt[8:6], j_w = icnt[5:3], k_w = icnt[2:0];
    wire [2:0] i_c = ccnt[8:6], j_c = ccnt[5:3], k_c = ccnt[2:0];

    // 发射级地址（当前发射元素）：A[i][k]、B[k][j]、C[i][j]（行主序）
    assign ta_addr  = {i_w, k_w};
    assign tb_addr  = {k_w, j_w};
    assign ca_raddr = {i_w, j_w};
    // 写回级地址（当前写回元素；外部用它组 c_waddr）
    assign c_addr   = waddr_w;

    // 每个输出元素 k=0 拍从 C 初值起步，其余拍用运行累加值
    assign acc_in = (k_c == 3'd0) ? c_rdata : acc;

    fp8_e4m3_mul u_mul (.a(ta_data), .b(tb_data), .p(prod));
    fp32_add     u_add (.a(acc_in), .b(prod),   .y(sum));

    // 写回级输出（k_c==7 延迟 1 拍对齐）
    assign c_we    = we_w;
    assign c_wdata = wdata_w;

    // 发射窗口：start 拍预发射 e=0；busy 拍继续发射 e=1..511（共 512 发射拍）
    wire issuing = (start && !busy) || (busy && (icnt < 10'd512));

    always @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0;
            done <= 1'b0;
            icnt <= 10'd0;
            ccnt <= 10'd0;
            v_c  <= 1'b0;
            v_w  <= 1'b0;
            we_w <= 1'b0;
            waddr_w <= 6'd0;
            wdata_w <= 32'h00000000;
            acc  <= 32'h00000000;
        end else begin
            done <= 1'b0;

            // 写回级：消费计算级结果
            v_w <= v_c;
            if (v_c) begin
                we_w    <= (k_c == 3'd7);
                waddr_w <= {i_c, j_c};
                wdata_w <= sum;
            end else begin
                we_w <= 1'b0;
            end

            // 计算级：消费上一拍发射元素的同步读数据
            v_c <= issuing;
            if (issuing) begin
                ccnt <= icnt;
            end
            if (v_c) begin
                acc <= sum;
            end

            // 发射级计数推进（空闲时归零，为下次启动准备）
            if (issuing) begin
                icnt <= icnt + 10'd1;
            end else if (!busy) begin
                icnt <= 10'd0;
            end

            // busy：start 拍后拉高，覆盖到最后一个计算拍（512 发射/计算拍）
            if (start && !busy) begin
                busy <= 1'b1;
            end else if (busy && v_c && (k_c == 3'd7) &&
                         (i_c == 3'd7) && (j_c == 3'd7)) begin
                busy <= 1'b0;
            end

            // done：最后一个元素写回落盘拍拉起（写回级收尾）
            if (v_w && we_w && (waddr_w == 6'd63)) begin
                done <= 1'b1;
            end
        end
    end
endmodule

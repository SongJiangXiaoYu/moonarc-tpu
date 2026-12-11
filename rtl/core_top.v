// core_top.v —— Moonarc MTX 计算核心顶层：FSM + 简单内存接口（v0.3 脉动阵列版）
//
// 指令进入方式：宿主握手（instr_valid/instr_ready，32bit RISC-V 编码，opcode=0x0B）。
// 编码字段语义（docs/ISA 2 节）：
//   TMMACC : {7'b0, rs2=Tb, rs1=Ta, 3'b000, rd=Cd, 7'h0B}
//   TZERO  : {12'b0, rs2=0, rs1=0, 3'b001, rd=Cd, 7'h0B}
//   TCONV  : {12'imm, rs1=Cs, 3'b010, rd=Td, 7'h0B}
//   TLOAD  : I 型 {imm12, rs1=x基址, 3'b011, rd=Td, 7'h0B}，地址 = x[rs1]+sext(imm)
//   TSTORE : S 型 {imm[11:5], rs2=Ts, rs1=x基址, 3'b100, imm[4:0], 7'h0B}
//   TADD   : {7'b0, rs2=Tb, rs1=Ta, 3'b101, rd=Td, 7'h0B}
// 内存接口：req/we/addr/wdata/rdata，字节地址小端，req&&ready 拍完成一次 32bit 事务。
// 异常：非法 funct3/funct7 -> error 脉冲；tile 地址非 4B 对齐 -> error 脉冲。
//
// v0.3：TMMACC/TADD/TCONV/TZERO 收编进 mtx_array（8x8 输出驻留脉动阵列），
//       C 累加器状态常驻阵列 lane；语义逐 bit 不变（ISA 2.1），节拍收紧见 mtx_array 头注。
module core_top #(
    parameter ARR_ROWS = 8        // 脉动阵列行数（1/2/4/8；FPGA 演示可取 2）
) (
    input             clk,
    input             rst,
    // 指令握手
    input             instr_valid,
    input      [31:0] instr,
    output            instr_ready,
    output            busy,
    output reg        done,
    output reg        error,
    // 标量寄存器堆宿主写口（x 基址装载；x0 恒 0）
    input             x_we,
    input      [4:0]  x_waddr,
    input      [31:0] x_wdata,
    // 内存接口（v0.3 CR-2026-002 备案：tile 级 512bit，64B/拍；ISA 64B 语义不变）
    output            mem_req,
    output            mem_we,
    output     [31:0] mem_addr,
    output    [511:0] mem_wdata,
    input     [511:0] mem_rdata,
    input             mem_ready
);
    // ------------------------------------------------------------ 状态编码
    localparam S_IDLE  = 2'd0,
               S_EXEC  = 2'd1,
               S_LOAD  = 2'd2,
               S_STORE = 2'd3;

    reg [1:0]  state;
    reg [31:0] base_addr;
    reg [31:0] ir;
    reg        s_ph;         // S_STORE 相位：0=发 T 读地址（同步 RF 1 拍），1=mem_req

    // ------------------------------------------------------------ 标量 RF
    reg [31:0] xrf [0:31];

    // ---------------------------------------------------------- 译码（输入指令）
    wire [2:0]  in_f3  = instr[14:12];
    wire [6:0]  in_f7  = instr[31:25];
    wire        dec_illegal;
    wire        op_tmmacc, op_tzero, op_tconv, op_tload, op_tstore, op_tadd;
    wire        op_tewmul, op_trmsnorm, op_tsoftmax, op_tscal, op_tsilu;

    mtx_decoder u_dec (
        .funct3(in_f3),
        .funct7(in_f7),
        .op_tmmacc(op_tmmacc),
        .op_tzero(op_tzero),
        .op_tconv(op_tconv),
        .op_tload(op_tload),
        .op_tstore(op_tstore),
        .op_tadd(op_tadd),
        .op_tewmul(op_tewmul),
        .op_trmsnorm(op_trmsnorm),
        .op_tsoftmax(op_tsoftmax),
        .op_tscal(op_tscal),
        .op_tsilu(op_tsilu),
        .illegal(dec_illegal)
    );
    wire is_elem = op_tewmul | op_trmsnorm | op_tsoftmax | op_tscal | op_tsilu;
    wire elem_start;

    wire [4:0]  in_rs1 = instr[19:15];
    wire [31:0] in_rs1_val = (in_rs1 == 5'd0) ? 32'h0 : xrf[in_rs1];
    wire [11:0] in_imm_i = instr[31:20];                       // TLOAD (I 型)
    wire [11:0] in_imm_s = {instr[31:25], instr[11:7]};        // TSTORE (S 型)
    wire [11:0] in_imm = op_tstore ? in_imm_s : in_imm_i;
    wire [31:0] in_addr = in_rs1_val + {{20{in_imm[11]}}, in_imm};
    wire        in_addr_ok = (in_addr[1:0] == 2'b00);

    // ------------------------------------------------------------ 已锁存字段
    wire [4:0] rd  = ir[11:7];
    wire [4:0] rs1 = ir[19:15];
    wire [4:0] rs2 = ir[24:20];
    wire [2:0] t_rd  = rd[2:0];
    wire [1:0] c_rd  = rd[1:0];
    wire [2:0] t_rs1 = rs1[2:0];
    wire [1:0] c_rs1 = rs1[1:0];
    wire [2:0] t_rs2 = rs2[2:0];

    // ------------------------------------------------------------ 阵列互连
    wire        arr_start;
    wire [1:0]  arr_op;
    wire [2:0]  arr_ra_idx, arr_rb_idx;
    wire [511:0] arr_ra_tile, arr_rb_tile;
    wire        arr_tw_we;
    wire [2:0]  arr_tw_idx;
    wire [511:0] arr_tw_tile;
    wire        arr_busy, arr_done;

    // 阵列 op 编码：0=TMMACC 1=TADD 2=TCONV 3=TZERO
    assign arr_op = op_tmmacc ? 2'd0 :
                    op_tadd   ? 2'd1 :
                    op_tconv  ? 2'd2 : 2'd3;
    wire [2:0]  arr_ta = instr[17:15];    // rs1[2:0]
    wire [2:0]  arr_tb = instr[22:20];    // rs2[2:0]
    // 起始组合脉冲（接受拍对齐阵列 RD 拍）：与 FSM 接受条件逐项一致
    wire accept = (state == S_IDLE) && instr_valid && !done && !error &&
                  !dec_illegal &&
                  !((op_tload || op_tstore) && !in_addr_ok) &&
                  (op_tmmacc || op_tzero || op_tconv || op_tadd || is_elem);
    assign arr_start  = accept && !is_elem;
    assign elem_start = accept && is_elem;

    wire [2:0] t_raddr_w32 = 3'd0;            // 32bit 旧口弃用（512bit tile 口替代）
    wire [31:0] t_rdata_w32;

    // 元素级引擎（v0.2，CR-2026-001）：与阵列共享 tensor_rf 读口/写口（互斥分派）
    wire        elem_busy, elem_done;
    wire [2:0]  elem_ra_idx, elem_rb_idx;
    wire        elem_tw_we;
    wire [2:0]  elem_tw_idx;
    wire [511:0] elem_tw_tile;
    wire [31:0] arr_c_scalar;
    reg         sel_elem;                  // 本次指令归属（accept 拍锁存）

    // 访存复用 RF 口：TSTORE 相位 0 走 ra 读口（同步 1 拍）；TLOAD 走 tw 写口
    wire        store_rd = (state == S_STORE) && !s_ph;
    wire        load_we  = (state == S_LOAD) && mem_ready;

    wire [2:0] rf_ra_idx = store_rd ? t_rs2 : (sel_elem ? elem_ra_idx : arr_ra_idx);
    wire [2:0] rf_rb_idx = sel_elem ? elem_rb_idx : arr_rb_idx;
    wire       rf_tw_we  = load_we  ? 1'b1  : (sel_elem ? elem_tw_we  : arr_tw_we);
    wire [2:0] rf_tw_idx = load_we  ? t_rd  : (sel_elem ? elem_tw_idx : arr_tw_idx);
    wire [511:0] rf_tw_tile = load_we ? mem_rdata : (sel_elem ? elem_tw_tile : arr_tw_tile);

    tensor_rf u_rf (
        .clk(clk), .rst(rst),
        .ra_idx(rf_ra_idx), .ra_tile(arr_ra_tile),
        .rb_idx(rf_rb_idx), .rb_tile(arr_rb_tile),
        .tw_we(rf_tw_we), .tw_idx(rf_tw_idx), .tw_tile(rf_tw_tile),
        .t_raddr_w32(7'd0), .t_rdata_w32(t_rdata_w32),
        .t_we32(1'b0), .t_waddr32(7'd0), .t_wdata32(32'h0)
    );

    mtx_array #(.ROWS(ARR_ROWS)) u_arr (
        .clk(clk), .rst(rst),
        .start(arr_start), .op(arr_op),
        .ta_idx(arr_ta), .tb_idx(arr_tb),
        .c_idx(op_tconv ? instr[16:15] : instr[6:5]),
        .tdst_idx(instr[9:7]),
        .ra_idx(arr_ra_idx), .ra_tile(arr_ra_tile),
        .rb_idx(arr_rb_idx), .rb_tile(arr_rb_tile),
        .tw_we(arr_tw_we), .tw_idx(arr_tw_idx), .tw_tile(arr_tw_tile),
        .busy(arr_busy), .done(arr_done),
        .cs_sel(instr[21:20]), .c_scalar(arr_c_scalar)
    );

    // 元素级引擎 op 编码：0=TEWMUL 1=TSCAL 2=TRMSNORM 3=TSOFTMAX 4=TSILU（ISA v0.3）
    wire [2:0] elem_op = op_tewmul   ? 3'd0 :
                         op_tscal    ? 3'd1 :
                         op_trmsnorm ? 3'd2 :
                         op_tsoftmax ? 3'd3 : 3'd4;
    mtx_elem u_elem (
        .clk(clk), .rst(rst), .start(elem_start), .op(elem_op),
        .ta_idx(instr[17:15]), .tb_idx(instr[22:20]), .tdst_idx(instr[9:7]),
        .cs_idx(instr[21:20]), .c_scalar(arr_c_scalar),
        .ra_idx(elem_ra_idx), .ra_tile(arr_ra_tile),
        .rb_idx(elem_rb_idx), .rb_tile(arr_rb_tile),
        .tw_we(elem_tw_we), .tw_idx(elem_tw_idx), .tw_tile(elem_tw_tile),
        .busy(elem_busy), .done(elem_done)
    );

    // ------------------------------------------------------------ 内存接口（tile 级 1-2 拍）
    assign mem_req   = (state == S_LOAD) || ((state == S_STORE) && s_ph);
    assign mem_we    = (state == S_STORE) && s_ph;
    assign mem_addr  = base_addr;
    assign mem_wdata = arr_ra_tile;              // S_STORE 相位 1：RF 同步读出的 tile

    // ------------------------------------------------------------ 握手/状态
    assign instr_ready = (state == S_IDLE) && !done && !error;
    assign busy        = (state != S_IDLE);

    // ------------------------------------------------------------ 主 FSM
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            done <= 1'b0;
            error <= 1'b0;
            base_addr <= 32'h0;
            ir <= 32'h0;
            s_ph <= 1'b0;
            sel_elem <= 1'b0;
        end else begin
            done <= 1'b0;
            error <= 1'b0;
            if (accept) sel_elem <= is_elem;

            case (state)
                S_IDLE: begin
                    if (instr_valid && instr_ready) begin
                        ir <= instr;
                        if (dec_illegal) begin
                            error <= 1'b1;                  // 非法 funct3/funct7
                        end else if ((op_tload || op_tstore) && !in_addr_ok) begin
                            error <= 1'b1;                  // tile 地址非 4B 对齐
                        end else if (op_tload) begin
                            state <= S_LOAD;
                            base_addr <= in_addr;
                        end else if (op_tstore) begin
                            state <= S_STORE;
                            s_ph <= 1'b0;
                            base_addr <= in_addr;
                        end else begin
                            state <= S_EXEC;                // 阵列 op（组合 start 已对齐）
                        end
                    end
                end

                S_EXEC: begin                            // 等阵列/元素引擎完成
                    if (sel_elem ? elem_done : arr_done) begin
                        state <= S_IDLE;
                        done <= 1'b1;
                    end
                end

                S_LOAD: begin                            // 512bit tile 级：1 拍（mem_ready=1）
                    if (mem_ready) begin
                        state <= S_IDLE;
                        done <= 1'b1;
                    end
                end

                S_STORE: begin                           // 2 拍（0=T 同步读地址，1=写）
                    if (!s_ph) begin
                        s_ph <= 1'b1;
                    end else if (mem_ready) begin
                        s_ph <= 1'b0;
                        state <= S_IDLE;
                        done <= 1'b1;
                    end
                end

                default: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end

    // 标量寄存器堆写入（x0 恒 0）
    always @(posedge clk) begin
        if (x_we && (x_waddr != 5'd0)) begin
            xrf[x_waddr] <= x_wdata;
        end
    end
endmodule

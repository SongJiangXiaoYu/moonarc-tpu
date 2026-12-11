// fpga_top.v —— Moonarc MTX 核 FPGA 演示顶层（ECP5 目标，自校验 demo）
//
// 演示程序（走完全部 6 条 MTX 指令）：
//   0: TLOAD  T0, x1(0x00)   -- 装载 tile A（行 i 全为 FP8(i+1)）
//   1: TLOAD  T1, x1(0x40)   -- 装载 tile B（单位阵）
//   2: TZERO  C0             -- 清累加器
//   3: TMMACC C0, T0, T1     -- C0 += A x B（512 MAC；期望 C[i][j]=A[i][j] 精确）
//   4: TCONV  T2, C0         -- T2 = FP8(C0)（精确，无舍入损失）
//   5: TSTORE T2, x1(0x80)   -- 结果写回内存
//   6: 自校验 mem[0x80..0xBF] == 期望（行 i 全为 FP8(i+1)）
// LED：led_done = 校验通过后慢闪；led_error = 任一指令异常/校验失败
`timescale 1ns/1ps
module fpga_top (
    input        clk,        // 板载时钟（ULX3S: 25MHz）
    input        rst_n,      // 复位按钮（低有效；上电由寄存器初值自动复位）
    output       led_done,
    output       led_error
);
    // ------------------------------------------------------------ 复位
    // ECP5 寄存器支持上电初值：rstcnt 上电为全 1，倒数结束后释放复位
    reg [4:0] rstcnt = 5'h1F;
    wire      rst = rstcnt[4] | ~rst_n;

    // ------------------------------------------------------------ 时钟分频
    // 布线后实测 Fmax=10.14MHz < 板载 25MHz —— 核心域 /4 分频到 6.25MHz（带裕量）
    reg [1:0] div = 2'b0;
    always @(posedge clk) div <= div + 2'd1;
    wire clk_core = div[1];

    always @(posedge clk_core) begin
        if (!rst_n) rstcnt <= 5'h1F;
        else if (rstcnt != 5'h0) rstcnt <= rstcnt - 5'd1;
    end

    // ------------------------------------------------------------ 核
    reg         instr_valid;
    reg  [31:0] instr;
    wire        instr_ready, busy, done, error;
    reg         x_we;
    reg  [4:0]  x_waddr;
    reg  [31:0] x_wdata;
    wire        mem_req, mem_we;
    wire [31:0] mem_addr;
    wire [511:0] mem_wdata;
    wire [511:0] mem_rdata;

    core_top u_core (
        .clk(clk_core), .rst(rst),
        .instr_valid(instr_valid), .instr(instr),
        .instr_ready(instr_ready), .busy(busy), .done(done), .error(error),
        .x_we(x_we), .x_waddr(x_waddr), .x_wdata(x_wdata),
        .mem_req(mem_req), .mem_we(mem_we), .mem_addr(mem_addr),
        .mem_wdata(mem_wdata), .mem_rdata(mem_rdata), .mem_ready(1'b1)
    );

    // ------------------------------------------------------------ 演示内存（1KB，组合读，512bit tile 视图）
    reg [31:0] mem [0:255];
    initial $readmemh("rtl/fpga/demo_mem.hex", mem);
    wire [31:0] widx = mem_addr[9:2];
    genvar gk;
    generate
        for (gk = 0; gk < 16; gk = gk + 1) begin : g_mr
            assign mem_rdata[32*gk +: 32] = mem[widx + gk];
        end
    endgenerate
    integer wk;
    always @(posedge clk_core) begin
        if (mem_req && mem_we)
            for (wk = 0; wk < 16; wk = wk + 1)
                mem[widx + wk] <= mem_wdata[32*wk +: 32];
    end

    // ------------------------------------------------------------ 指令 ROM（concat 编码，ISA 2 节）
    // TLOAD : {imm12, rs1, 3'b011, rd, 7'h0B}
    // TZERO : {12'b0, rs2=0, rs1=0, 3'b001, rd, 7'h0B}
    // TMMACC: {7'b0, rs2, rs1, 3'b000, rd, 7'h0B}
    // TCONV : {12'b0, rs1=Cs, 3'b010, rd, 7'h0B}
    // TSTORE: {imm[11:5], rs2, rs1, 3'b100, imm[4:0], 7'h0B}
    reg [31:0] rom [0:6];
    initial begin
        rom[0] = {12'h000, 5'd1, 3'b011, 5'd0, 7'h0B};          // TLOAD  T0, 0(x1)
        rom[1] = {12'h040, 5'd1, 3'b011, 5'd1, 7'h0B};          // TLOAD  T1, 0x40(x1)
        rom[2] = {7'b0, 5'd0, 5'd0, 3'b001, 5'd0, 7'h0B};       // TZERO  C0
        rom[3] = {7'b0, 5'd1, 5'd0, 3'b000, 5'd0, 7'h0B};       // TMMACC C0, T0, T1
        rom[4] = {12'h000, 5'd0, 3'b010, 5'd2, 7'h0B};          // TCONV  T2, C0
        rom[5] = {7'd4, 5'd2, 5'd1, 3'b100, 5'd0, 7'h0B};       // TSTORE T2, 0x80(x1)（imm=0x080: 高7位=4, 低5位=0）
        rom[6] = 32'h0000000B;                                   // 哨兵（非法 -> error，正常不执行）
    end

    // ------------------------------------------------------------ 期望值：word w -> {4 x FP8(w/2+1)}
    function [7:0] fp8_int;
        input [2:0] i;
        begin
            case (i)
                3'd0: fp8_int = 8'h38; 3'd1: fp8_int = 8'h40;
                3'd2: fp8_int = 8'h44; 3'd3: fp8_int = 8'h48;
                3'd4: fp8_int = 8'h4C; 3'd5: fp8_int = 8'h50;
                3'd6: fp8_int = 8'h54; default: fp8_int = 8'h58;
            endcase
        end
    endfunction

    // ------------------------------------------------------------ 测序器
    localparam P_INIT = 3'd0, P_FETCH = 3'd1, P_WAIT = 3'd2,
               P_CHECK = 3'd3, P_OK = 3'd4, P_ERR = 3'd5;
    reg [2:0]  phase;
    reg [2:0]  pc;
    reg [4:0]  cw;              // 校验字计数
    reg [23:0] blink;

    always @(posedge clk_core) begin
        if (rst) begin
            phase <= P_INIT;
            pc <= 3'd0;
            cw <= 5'd0;
            instr_valid <= 1'b0;
            instr <= 32'h0;
            x_we <= 1'b0; x_waddr <= 5'd0; x_wdata <= 32'h0;
            blink <= 24'h0;
        end else begin
            x_we <= 1'b0;
            blink <= blink + 24'd1;
            case (phase)
                P_INIT: begin                       // 装载 x1 = 0（基址）
                    x_we <= 1'b1; x_waddr <= 5'd1; x_wdata <= 32'h0;
                    phase <= P_FETCH;
                end
                P_FETCH: begin
                    instr <= rom[pc];
                    instr_valid <= 1'b1;
                    if (instr_ready) phase <= P_WAIT;
                end
                P_WAIT: begin
                    instr_valid <= 1'b0;
                    if (error) phase <= P_ERR;
                    else if (done) begin
                        if (pc == 3'd5) begin
                            cw <= 5'd0;
                            phase <= P_CHECK;
                        end else begin
                            pc <= pc + 3'd1;
                            phase <= P_FETCH;
                        end
                    end
                end
                P_CHECK: begin
                    // 期望 word = {4 x FP8(cw/2+1)} = fp8_int(cw[4:1])
                    if (mem[32 + cw] !== {4{fp8_int(cw[4:1])}}) begin
                        phase <= P_ERR;
                    end else if (cw == 5'd15) begin
                        phase <= P_OK;
                    end else begin
                        cw <= cw + 5'd1;
                    end
                end
                P_OK:  ;                            // 停在这，LED 慢闪
                P_ERR: ;                            // 停在这，error LED 常亮
                default: phase <= P_ERR;
            endcase
        end
    end

    assign led_done  = (phase == P_OK)  ? blink[23] : 1'b0;
    assign led_error = (phase == P_ERR) ? 1'b1 : 1'b0;
endmodule

// tb_core_top.v —— core_top 集成测试平台
//   程序1：TLOAD x2 -> TZERO -> TMMACC -> TCONV -> TSTORE（对照黄金向量逐 bit 比对内存）
//   程序2：TLOAD x2 -> TADD -> TSTORE（逐元素加通路）
//   异常：非法 funct3 / funct7!=0 / tile 地址非 4B 对齐 -> error
`timescale 1ns/1ps
module tb_core_top;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst = 1'b1;

    reg         instr_valid;
    reg  [31:0] instr;
    wire        instr_ready, busy, done, error;

    reg         x_we;
    reg  [4:0]  x_waddr;
    reg  [31:0] x_wdata;

    wire        mem_req, mem_we;
    wire [31:0] mem_addr;
    wire [511:0] mem_wdata;
    wire        mem_ready = 1'b1;

    reg  [31:0] mem [0:2047];
    reg  [31:0] exp1 [0:15];
    reg  [31:0] exp2 [0:15];

    integer npass, nfail, i, wk;
    reg got_done, got_err;

    // 512bit tile 视图（小端字序：word k = mem[widx+k]）
    wire [31:0] widx = mem_addr[12:2];
    wire [511:0] mem_rdata;
    genvar gk;
    generate
        for (gk = 0; gk < 16; gk = gk + 1) begin : g_mr
            assign mem_rdata[32*gk +: 32] = mem_req ? mem[widx + gk] : 32'hxxxxxxxx;
        end
    endgenerate

    always @(posedge clk) begin
        if (mem_req && mem_we)
            for (wk = 0; wk < 16; wk = wk + 1)
                mem[widx + wk] <= mem_wdata[32*wk +: 32];
    end

    core_top dut (
        .clk(clk), .rst(rst),
        .instr_valid(instr_valid), .instr(instr),
        .instr_ready(instr_ready), .busy(busy), .done(done), .error(error),
        .x_we(x_we), .x_waddr(x_waddr), .x_wdata(x_wdata),
        .mem_req(mem_req), .mem_we(mem_we), .mem_addr(mem_addr),
        .mem_wdata(mem_wdata), .mem_rdata(mem_rdata), .mem_ready(mem_ready)
    );

    // 指令构造（opcode = 0x0B）
    function [31:0] mk_r;
        input [2:0] f3;
        input [4:0] rd, rs1, rs2;
        begin
            mk_r = {7'h00, rs2, rs1, f3, rd, 7'h0B};
        end
    endfunction

    function [31:0] mk_i;
        input [2:0] f3;
        input [4:0] rd, rs1;
        input [11:0] imm;
        begin
            mk_i = {imm, rs1, f3, rd, 7'h0B};
        end
    endfunction

    function [31:0] mk_s;
        input [2:0] f3;
        input [4:0] rs2, rs1;
        input [11:0] imm;
        begin
            mk_s = {imm[11:5], rs2, rs1, f3, imm[4:0], 7'h0B};
        end
    endfunction

    task chk;
        input [255:0] name;
        input cond;
        begin
            if (cond) npass = npass + 1;
            else begin
                nfail = nfail + 1;
                $display("FAIL %0s", name);
            end
        end
    endtask

    task xset;
        input [4:0] a;
        input [31:0] d;
        begin
            @(negedge clk);
            x_we = 1; x_waddr = a; x_wdata = d;
            @(negedge clk);
            x_we = 0;
        end
    endtask

    task do_instr;
        input [31:0] i0;
        input expect_err;
        begin
            @(negedge clk);
            while (instr_ready !== 1'b1) @(negedge clk);
            instr = i0; instr_valid = 1;
            @(negedge clk);                 // 接受发生在其间的 posedge
            instr_valid = 0;
            got_done = 0; got_err = 0;
            while (!got_done && !got_err) begin
                if (done) got_done = 1;
                else if (error) got_err = 1;
                else @(negedge clk);
            end
            if (expect_err) begin
                if (!(got_err && !got_done)) begin
                    $display("  (instr=%h expected error, got done=%b err=%b)", i0, got_done, got_err);
                end
                chk("expect error", got_err && !got_done);
            end else begin
                if (!(got_done && !got_err)) begin
                    $display("  (instr=%h expected done, got done=%b err=%b)", i0, got_done, got_err);
                end
                chk("expect done", got_done && !got_err);
            end
        end
    endtask

    initial begin
        npass = 0; nfail = 0;
        instr_valid = 0; instr = 0;
        x_we = 0; x_waddr = 0; x_wdata = 0;

        $readmemh("tb/vectors/prog_mem.txt", mem, 1024);   // 0x1000 起
        $readmemh("tb/vectors/exp_mem1.txt", exp1);        // 期望 @0x1080
        $readmemh("tb/vectors/exp_mem2.txt", exp2);        // 期望 @0x1180

        repeat (3) @(negedge clk);
        rst = 1'b0;

        // 标量基址寄存器
        xset(5'd1, 32'h00001000);
        xset(5'd2, 32'h00001100);

        // ================= 程序1：TLOAD x2 -> TZERO -> TMMACC -> TCONV -> TSTORE
        do_instr(mk_i(3'b011, 5'd0, 5'd1, 12'h000), 1'b0);  // TLOAD T0, 0(x1)   @0x1000
        do_instr(mk_i(3'b011, 5'd1, 5'd1, 12'h040), 1'b0);  // TLOAD T1, 0x40(x1) @0x1040
        do_instr(mk_r(3'b001, 5'd0, 5'd0, 5'd0), 1'b0);     // TZERO C0
        do_instr(mk_r(3'b000, 5'd0, 5'd0, 5'd1), 1'b0);     // TMMACC C0, T0, T1
        do_instr(mk_i(3'b010, 5'd2, 5'd0, 12'h000), 1'b0);  // TCONV T2, C0
        do_instr(mk_s(3'b100, 5'd2, 5'd1, 12'h080), 1'b0);  // TSTORE T2, 0x80(x1) @0x1080

        for (i = 0; i < 16; i = i + 1) begin
            if (mem[1056 + i] === exp1[i]) begin
                npass = npass + 1;
            end else begin
                nfail = nfail + 1;
                if (nfail <= 10)
                    $display("FAIL prog1 mem[%0d]=%h exp=%h", i, mem[1056 + i], exp1[i]);
            end
        end
        $display("tb_core_top: program1 (TLOAD x2 -> TZERO -> TMMACC -> TCONV -> TSTORE) checked");

        // ================= 程序2：TLOAD x2 -> TADD -> TSTORE
        do_instr(mk_i(3'b011, 5'd0, 5'd2, 12'h000), 1'b0);  // TLOAD T0, 0(x2)   @0x1100
        do_instr(mk_i(3'b011, 5'd1, 5'd2, 12'h040), 1'b0);  // TLOAD T1, 0x40(x2) @0x1140
        do_instr(mk_r(3'b101, 5'd2, 5'd0, 5'd1), 1'b0);     // TADD T2, T0, T1
        do_instr(mk_s(3'b100, 5'd2, 5'd2, 12'h080), 1'b0);  // TSTORE T2, 0x80(x2) @0x1180

        for (i = 0; i < 16; i = i + 1) begin
            if (mem[1120 + i] === exp2[i]) begin
                npass = npass + 1;
            end else begin
                nfail = nfail + 1;
                if (nfail <= 10)
                    $display("FAIL prog2 mem[%0d]=%h exp=%h", i, mem[1120 + i], exp2[i]);
            end
        end
        $display("tb_core_top: program2 (TLOAD x2 -> TADD -> TSTORE) checked");

        // ================= 异常路径（v0.3：110/111 已定义新指令，非法样本换成真非法）
        do_instr({7'h03, 5'd0, 5'd0, 3'b110, 5'd0, 7'h0B}, 1'b1);     // f3=110 f7=3 非法
        do_instr({7'h02, 5'd0, 5'd0, 3'b111, 5'd0, 7'h0B}, 1'b1);     // f3=111 f7=2 非法
        do_instr({7'h01, 5'd0, 5'd0, 3'b000, 5'd0, 7'h0B}, 1'b1);     // funct7 != 0
        do_instr(mk_i(3'b011, 5'd0, 5'd1, 12'h002), 1'b1);            // TLOAD 非对齐
        do_instr(mk_s(3'b100, 5'd0, 5'd1, 12'h006), 1'b1);            // TSTORE 非对齐

        // ================= v0.2/v0.3 新指令贯通冒烟（core_top 分派 -> mtx_elem）
        do_instr(mk_r(3'b110, 5'd2, 5'd0, 5'd1), 1'b0);               // TEWMUL T2, T0, T1
        do_instr(mk_r(3'b111, 5'd2, 5'd0, 5'd0), 1'b0);               // TSCAL T2, T0, C0
        do_instr({7'h01, 5'd0, 5'd2, 3'b111, 5'd3, 7'h0B}, 1'b0);     // TSILU T3, T2

        $display("tb_core_top: %0d checks, %0d fails", npass, nfail);
        if (nfail == 0)
            $display("TBRESULT tb_core_top PASS checks=%0d fails=0", npass);
        else
            $display("TBRESULT tb_core_top FAIL checks=%0d fails=%0d", npass, nfail);
        $finish;
    end
endmodule

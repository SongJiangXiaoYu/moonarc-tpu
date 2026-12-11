// tb_cross_check.v —— ISA 模拟器 vs RTL 逐 bit 交叉对照（通用测试台）
// 每次运行读取 xchk/ 下的向量：prog.txt(指令字) n.txt(指令数)
//   mem_init.txt(初始内存 2048 字) mem_exp.txt(期望内存 2048 字)
// 执行程序后比对整个 8KB 内存窗口，报告 TBRESULT。
`timescale 1ns/1ps
module tb_cross_check;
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

    reg [31:0] mem [0:2047];
    reg [31:0] expm [0:2047];
    reg [31:0] prog [0:31];
    reg [31:0] nm [0:0];
    wire [31:0] n_instr = nm[0];

    // 512bit tile 视图（内存仍为 32bit 字数组，小端字序：word k = mem[widx+k]）
    wire [31:0] widx = mem_addr[12:2];
    wire [511:0] mem_rdata;
    genvar gk;
    generate
        for (gk = 0; gk < 16; gk = gk + 1) begin : g_mr
            assign mem_rdata[32*gk +: 32] = mem_req ? mem[widx + gk] : 32'hxxxxxxxx;
        end
    endgenerate

    integer npass, nfail, i, wk;
    reg got_done, got_err;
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
        begin
            @(negedge clk);
            while (instr_ready !== 1'b1) @(negedge clk);
            instr = i0; instr_valid = 1;
            @(negedge clk);
            instr_valid = 0;
            got_done = 0; got_err = 0;
            while (!got_done && !got_err) begin
                if (done) got_done = 1;
                else if (error) got_err = 1;
                else @(negedge clk);
            end
            if (!(got_done && !got_err)) begin
                nfail = nfail + 1;
                $display("FAIL instr=%h done=%b err=%b", i0, got_done, got_err);
            end else npass = npass + 1;
        end
    endtask

    initial begin
        npass = 0; nfail = 0;
        instr_valid = 0; instr = 0;
        x_we = 0; x_waddr = 0; x_wdata = 0;

        $readmemh("xchk/mem_init.txt", mem);
        $readmemh("xchk/mem_exp.txt", expm);
        $readmemh("xchk/prog.txt", prog);
        $readmemh("xchk/n.txt", nm);

        repeat (3) @(negedge clk);
        rst = 1'b0;

        xset(5'd1, 32'h00001000);
        xset(5'd2, 32'h00001100);

        for (i = 0; i < n_instr[7:0]; i = i + 1)
            do_instr(prog[i]);

        // 全窗口 2048 字逐 bit 比对
        for (i = 0; i < 2048; i = i + 1) begin
            if (mem[i] === expm[i]) begin
                npass = npass + 1;
            end else begin
                nfail = nfail + 1;
                if (nfail <= 10)
                    $display("FAIL mem[%0d]=%h exp=%h", i, mem[i], expm[i]);
            end
        end

        $display("tb_cross_check: %0d checks, %0d fails", npass, nfail);
        if (nfail == 0)
            $display("TBRESULT tb_cross_check PASS checks=%0d fails=0", npass);
        else
            $display("TBRESULT tb_cross_check FAIL checks=%0d fails=%0d", npass, nfail);
        $finish;
    end
endmodule

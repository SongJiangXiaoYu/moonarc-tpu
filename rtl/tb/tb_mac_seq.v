// tb_mac_seq.v —— 顺序 MAC 引擎测试平台（TMMACC：C += Ta x Tb，8x8x8）
//   黄金向量：rtl/tools/gen_vectors.py（FP8 参考编解码 + FP32 RNE 固定 k 顺序累加）
//   同时校验 TMMACC 恰好 512 个 MAC 周期。
`timescale 1ns/1ps
module tb_mac_seq;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst = 1'b1;

    // mac_seq <-> tensor_rf
    reg         start;
    reg  [2:0]  ta_idx, tb_idx;
    reg  [1:0]  cd_idx;
    wire [5:0]  ta_addr, tb_addr, ca_raddr, c_addr;
    wire [7:0]  ta_data, tb_data;
    wire [31:0] c_rdata, c_wdata;
    wire        c_we, busy, done;

    // 装载阶段写口（与 mac 写口二选一）
    reg         sel_load;
    reg         t_we8;
    reg  [8:0]  t_waddr8;
    reg  [7:0]  t_wdata8;
    reg         l_c_we;
    reg  [7:0]  l_c_addr;
    reg  [31:0] l_c_data;
    reg  [7:0]  c_raddr;

    wire        c_we_rf    = sel_load ? l_c_we   : c_we;
    wire [7:0]  c_waddr_rf = sel_load ? l_c_addr : {cd_idx, c_addr};
    wire [31:0] c_wdata_rf = sel_load ? l_c_data : c_wdata;

    // C 读口：MAC 运行时由 mac 寻址，装载/校验阶段由 tb 寻址
    wire        mac_active = busy | start;
    wire [7:0]  c_raddr_rf = mac_active ? {cd_idx, ca_raddr} : c_raddr;

    wire [31:0] t_rdata_w32;

    reg  [7:0]  vta [0:4095];
    reg  [7:0]  vtb [0:4095];
    reg  [31:0] vci [0:4095];
    reg  [31:0] vce [0:4095];

    integer npass, nfail, e, base, ncase, c, cyc;
    reg [5:0]  en;
    reg [31:0] expw;

    tensor_rf u_rf (
        .clk(clk),
        .t_raddr_a({ta_idx, ta_addr}), .t_rdata_a(ta_data),
        .t_raddr_b({tb_idx, tb_addr}), .t_rdata_b(tb_data),
        .t_raddr_w32(7'h0), .t_rdata_w32(t_rdata_w32),
        .t_we8(t_we8), .t_waddr8(t_waddr8), .t_wdata8(t_wdata8),
        .t_we32(1'b0), .t_waddr32(7'h0), .t_wdata32(32'h0),
        .c_raddr(c_raddr_rf), .c_rdata(c_rdata),
        .c_we(c_we_rf), .c_waddr(c_waddr_rf), .c_wdata(c_wdata_rf),
        .c_zero(1'b0), .c_zidx(2'h0)
    );

    mac_seq u_mac (
        .clk(clk), .rst(rst), .start(start),
        .ta_idx(ta_idx), .tb_idx(tb_idx), .cd_idx(cd_idx),
        .ta_data(ta_data), .tb_data(tb_data),
        .c_rdata(c_rdata),
        .ta_addr(ta_addr), .tb_addr(tb_addr), .ca_raddr(ca_raddr), .c_addr(c_addr),
        .c_we(c_we), .c_wdata(c_wdata),
        .busy(busy), .done(done)
    );

    // busy 周期计数（TMMACC 应为 512 个 MAC 周期）
    always @(posedge clk) begin
        if (rst) cyc <= 0;
        else if (busy) cyc <= cyc + 1;
    end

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

    initial begin
        npass = 0; nfail = 0;
        start = 0; t_we8 = 0; t_waddr8 = 0; t_wdata8 = 0;
        l_c_we = 0; l_c_addr = 0; l_c_data = 0;
        sel_load = 1; c_raddr = 0;
        ta_idx = 0; tb_idx = 1; cd_idx = 0;

        $readmemh("tb/vectors/mac_ta.txt", vta);
        $readmemh("tb/vectors/mac_tb.txt", vtb);
        $readmemh("tb/vectors/mac_cinit.txt", vci);
        $readmemh("tb/vectors/mac_cexp.txt", vce);

        ncase = 0;
        e = 0;
        while (((^vta[e]) !== 1'bx) && (ncase < 64)) begin
            ncase = ncase + 1;
            e = e + 64;
        end
        $display("tb_mac_seq: %0d TMMACC cases", ncase);

        repeat (3) @(negedge clk);
        rst = 1'b0;

        for (c = 0; c < ncase; c = c + 1) begin
            base = c * 64;
            // 装载 Ta -> T0, Tb -> T1, C 初值 -> C0
            sel_load = 1;
            for (e = 0; e < 64; e = e + 1) begin
                en = e;
                @(negedge clk);
                t_we8 = 1; t_waddr8 = {3'd0, en}; t_wdata8 = vta[base + e];
            end
            for (e = 0; e < 64; e = e + 1) begin
                en = e;
                @(negedge clk);
                t_waddr8 = {3'd1, en}; t_wdata8 = vtb[base + e];
            end
            for (e = 0; e < 64; e = e + 1) begin
                en = e;
                @(negedge clk);
                t_we8 = 0; l_c_we = 1;
                l_c_addr = {2'd0, en}; l_c_data = vci[base + e];
            end
            @(negedge clk);
            l_c_we = 0;

            // 启动 TMMACC
            sel_load = 0;
            cyc = 0;
            @(negedge clk);
            start = 1;
            @(negedge clk);
            start = 0;
            wait (done == 1'b1);
            @(negedge clk);
            chk("TMMACC 512 cycles", cyc == 512);

            // 逐元素比对 C0（同步读：给地址后等一拍再采样）
            for (e = 0; e < 64; e = e + 1) begin
                en = e;
                c_raddr = {2'd0, en};
                @(negedge clk);
                #1;
                expw = vce[base + e];
                if (c_rdata === expw) begin
                    npass = npass + 1;
                end else begin
                    nfail = nfail + 1;
                    if (nfail <= 10)
                        $display("FAIL TMMACC case %0d elem %0d: got=%h exp=%h", c, e, c_rdata, expw);
                end
            end
        end

        $display("tb_mac_seq: %0d checks, %0d fails", npass, nfail);
        if (nfail == 0)
            $display("TBRESULT tb_mac_seq PASS checks=%0d fails=0", npass);
        else
            $display("TBRESULT tb_mac_seq FAIL checks=%0d fails=%0d", npass, nfail);
        $finish;
    end
endmodule

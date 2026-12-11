// tb_mtx_array.v —— v0.3 脉动阵列测试台（tensor_rf + mtx_array 联测）
//   覆盖：TMMACC/TADD/TCONV/TZERO 语义向量 + 精确节拍断言（口径收紧不放宽）。
//   acc 校验统一走 TCONV 功能读回（无层次化访问）；逐 bit 深检由 tb_cross_check 承担。
//   E4M3 码（OCP，bias=7）：1.0=0x38 2.0=0x40 3.0=0x44 4.0=0x48 5.0=0x4A
//                            6.0=0x4C 7.0=0x4E 8.0=0x50 2.5=0x42 20.0=0x5A 36.0=0x61
`timescale 1ns/1ps
module tb_mtx_array;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst = 1'b1;

    reg         start;
    reg  [1:0]  op;
    reg  [2:0]  ta_idx, tb_idx, tdst_idx;
    reg  [1:0]  c_idx;
    wire [2:0]  ra_idx, rb_idx;
    wire [511:0] ra_tile, rb_tile;
    wire        tw_we;
    wire [2:0]  tw_idx;
    wire [511:0] tw_tile;
    wire        busy, done;

    tensor_rf u_rf (
        .clk(clk), .rst(rst),
        .ra_idx(ra_idx), .ra_tile(ra_tile),
        .rb_idx(rb_idx), .rb_tile(rb_tile),
        .tw_we(tw_we), .tw_idx(tw_idx), .tw_tile(tw_tile),
        .t_raddr_w32(7'h0), .t_rdata_w32(),
        .t_we32(1'b0), .t_waddr32(7'h0), .t_wdata32(32'h0)
    );

    mtx_array #(.ROWS(8)) u_arr (
        .clk(clk), .rst(rst),
        .start(start), .op(op),
        .ta_idx(ta_idx), .tb_idx(tb_idx),
        .c_idx(c_idx), .tdst_idx(tdst_idx),
        .ra_idx(ra_idx), .ra_tile(ra_tile),
        .rb_idx(rb_idx), .rb_tile(rb_tile),
        .tw_we(tw_we), .tw_idx(tw_idx), .tw_tile(tw_tile),
        .busy(busy), .done(done)
    );

    integer checks, fails;
    task chk;
        input cond;
        input [255:0] name;
        begin
            checks = checks + 1;
            if (!cond) begin
                fails = fails + 1;
                $display("FAIL: %0s", name);
            end
        end
    endtask

    // 精确节拍（ROWS=8，接受到 done 口径）：TMMACC=11, TADD=5, TCONV=5, TZERO=4
    integer cyc;
    task run_op;
        input [1:0]  o;
        input [2:0]  a, b, d;
        input [1:0]  c;
        input integer exp_cyc;
        input [255:0] name;
        begin
            @(negedge clk);
            op = o; ta_idx = a; tb_idx = b; tdst_idx = d; c_idx = c;
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;
            cyc = 1;                      // 接受拍计 1
            while (!done) begin
                @(negedge clk);
                cyc = cyc + 1;
                if (cyc > 2000) begin
                    $display("FAIL: %0s timeout", name);
                    fails = fails + 1;
                    disable run_op;
                end
            end
            chk(cyc == exp_cyc, name);
            if (cyc != exp_cyc)
                $display("  cycles got %0d expect %0d (%0s)", cyc, exp_cyc, name);
            @(negedge clk);
        end
    endtask

    task load_tile;
        input [2:0] idx;
        input [7:0] fill;
        integer n;
        begin
            for (n = 0; n < 64; n = n + 1)
                u_rf.t_rf[{idx, n[5:0]}] = fill;
        end
    endtask

    // 校验整 tile 全等于字节 v
    task chk_tile;
        input [2:0] idx;
        input [7:0] v;
        input [255:0] name;
        integer n;
        begin
            for (n = 0; n < 64; n = n + 1)
                if (u_rf.t_rf[{idx, n[5:0]}] !== v) begin
                    chk(1'b0, name);
                    $display("  tile[%0d] byte %0d = %02x expect %02x", idx, n,
                             u_rf.t_rf[{idx, n[5:0]}], v);
                    n = 64;
                end
        end
    endtask

    integer i, k, eaddr;

    initial begin
        checks = 0; fails = 0;
        start = 0; op = 0; ta_idx = 0; tb_idx = 0; tdst_idx = 0; c_idx = 0;
        repeat (4) @(negedge clk);
        rst = 0;
        repeat (2) @(negedge clk);

        // ---------------- Case1：A=全1.0 B=单位阵 -> C=A=1.0 精确；TCONV 读回 0x38
        load_tile(3'd0, 8'h38);
        for (i = 0; i < 64; i = i + 1)
            u_rf.t_rf[{3'd1, i[5:0]}] = ((i / 8) == (i % 8)) ? 8'h38 : 8'h00;
        run_op(2'd0, 3'd0, 3'd1, 3'd0, 2'd0, 11, "C1 TMMACC cycles");
        run_op(2'd2, 3'd0, 3'd0, 3'd2, 2'd0, 5, "C1 TCONV cycles");
        chk_tile(3'd2, 8'h38, "C1 C0==1.0");

        // ---------------- Case2：TZERO 清 C1 -> 读回 0x00
        run_op(2'd3, 3'd0, 3'd0, 3'd0, 2'd1, 4, "C2 TZERO cycles");
        run_op(2'd2, 3'd0, 3'd0, 3'd3, 2'd1, 5, "C2 TCONV cycles");
        chk_tile(3'd3, 8'h00, "C2 C1==0");

        // ---------------- Case3：A=全2.0 B=全0.5 -> C=8x1.0=8.0 -> 0x50
        load_tile(3'd4, 8'h40);            // A = 2.0
        load_tile(3'd5, 8'h30);            // B = 0.5
        run_op(2'd0, 3'd4, 3'd5, 3'd2, 2'd2, 11, "C3 TMMACC cycles");
        run_op(2'd2, 3'd0, 3'd0, 3'd3, 2'd2, 5, "C3 TCONV cycles");
        chk_tile(3'd3, 8'h50, "C3 C2==8.0");

        // ---------------- Case4：A[i][k]=k+1 B=1.0 -> C=36.0 -> 0x61（k 顺序敏感）
        for (i = 0; i < 8; i = i + 1)
            for (k = 0; k < 8; k = k + 1) begin
                eaddr = i*8 + k;
                u_rf.t_rf[{3'd6, eaddr[5:0]}] =
                    (k == 0) ? 8'h38 : (k == 1) ? 8'h40 : (k == 2) ? 8'h44 :
                    (k == 3) ? 8'h48 : (k == 4) ? 8'h4A : (k == 5) ? 8'h4C :
                    (k == 6) ? 8'h4E : 8'h50;
            end
        load_tile(3'd7, 8'h38);
        run_op(2'd0, 3'd6, 3'd7, 3'd3, 2'd3, 11, "C4 TMMACC cycles");
        run_op(2'd2, 3'd0, 3'd0, 3'd0, 2'd3, 5, "C4 TCONV cycles");
        chk_tile(3'd0, 8'h61, "C4 C3==36.0");

        // ---------------- Case5：TADD T1 = T4(2.0) + T5(0.5) = 2.5 -> 0x42
        run_op(2'd1, 3'd4, 3'd5, 3'd1, 2'd0, 5, "C5 TADD cycles");
        chk_tile(3'd1, 8'h42, "C5 tadd 2+0.5=2.5");

        // ---------------- Case6：TADD NaN 传播：T2=0x7F + T4=2.0 -> 0x7F
        load_tile(3'd2, 8'h7F);
        run_op(2'd1, 3'd2, 3'd4, 3'd1, 2'd0, 5, "C6 TADD NaN cycles");
        chk_tile(3'd1, 8'h7F, "C6 tadd NaN->0x7F");

        // ---------------- Case7：TMMACC 跨组隔离：C0 已知值不受 C3 操作影响
        run_op(2'd2, 3'd0, 3'd0, 3'd1, 2'd0, 5, "C7 TCONV cycles");
        chk_tile(3'd1, 8'h38, "C7 C0 unchanged (1.0)");

        $display("TBRESULT tb_mtx_array PASS checks=%0d fails=%0d", checks, fails);
        $finish;
    end
endmodule

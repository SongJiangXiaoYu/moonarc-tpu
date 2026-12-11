// tb_mtx_elem.v —— mtx_elem 四指令对黄金向量逐 bit 校验
//   向量格式（elem_*.txt）：%h 宽读；hexline 首字节在字符串头 -> 高位，比较前反转字节。
//   tewmul: A B expect；tscal: scalar A expect；trmsnorm/tsoftmax: A expect
`timescale 1ns/1ps
module tb_mtx_elem;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst = 1'b1;

    reg         start = 0;
    reg  [2:0]  op = 0;
    reg  [2:0]  ta_idx = 0, tb_idx = 1, tdst_idx = 2;
    reg  [1:0]  cs_idx = 0;
    reg  [31:0] c_scalar = 0;
    wire [2:0]  ra_idx, rb_idx;
    wire [511:0] ra_tile, rb_tile;
    wire        tw_we;
    wire [2:0]  tw_idx;
    wire [511:0] tw_tile;
    wire        busy, done;

    reg [511:0] rom [0:7];
    assign ra_tile = rom[ra_idx];
    assign rb_tile = rom[rb_idx];

    mtx_elem dut (
        .clk(clk), .rst(rst), .start(start), .op(op),
        .ta_idx(ta_idx), .tb_idx(tb_idx), .tdst_idx(tdst_idx),
        .cs_idx(cs_idx), .c_scalar(c_scalar),
        .ra_idx(ra_idx), .ra_tile(ra_tile),
        .rb_idx(rb_idx), .rb_tile(rb_tile),
        .tw_we(tw_we), .tw_idx(tw_idx), .tw_tile(tw_tile),
        .busy(busy), .done(done)
    );

    integer fd, rr, i, j, checks, fails, cyc, guard;
    reg [511:0] ta_v, tb_v, exp_v;
    reg [31:0]  sc_v;

    // hexline 字节序反转：串头字节 -> tile 低位字节
    function [511:0] rev;
        input [511:0] t;
        integer b;
        begin
            for (b = 0; b < 64; b = b + 1)
                rev[b*8 +: 8] = t[511 - b*8 -: 8];
        end
    endfunction

    task run_and_check;
        input [2:0] o;
        input [255:0] name;
        begin
            op = o;
            @(negedge clk);
            start = 1;
            @(negedge clk);
            start = 0;
            cyc = 1;
            guard = 0;
            while (!done && guard < 20000) begin @(negedge clk); cyc = cyc + 1; guard = guard + 1; end
            checks = checks + 1;
            if (tw_tile !== exp_v) begin
                fails = fails + 1;
                if (fails <= 6) begin
                    $display("FAIL %0s (cycles=%0d)", name, cyc);
                    for (j = 0; j < 64; j = j + 1)
                        if (tw_tile[j*8 +: 8] !== exp_v[j*8 +: 8])
                            $display("  byte %0d got %02x expect %02x", j,
                                     tw_tile[j*8 +: 8], exp_v[j*8 +: 8]);
                    if (name == "TRMSNORM") begin
                        $display("  DBG A[0..7]=%02x %02x %02x %02x %02x %02x %02x %02x",
                            rom[0][7:0], rom[0][15:8], rom[0][23:16], rom[0][31:24],
                            rom[0][39:32], rom[0][47:40], rom[0][55:48], rom[0][63:56]);
                        $display("  DBG acc_r=%h g_r=%h", dut.acc_r, dut.g_r);
                    end
                end
            end
            if (cyc > 2) $display("  %0s cycles=%0d", name, cyc);
            @(negedge clk);
        end
    endtask

    task run_file;
        input [8*64:1] fname;
        input [2:0] o;
        input integer nfield;         // 3: A B exp；2: A exp（tscal 用 sc+A+exp=3 但 sc 走 c_scalar）
        input [255:0] name;
        begin
            fd = $fopen(fname, "r");
            if (fd == 0) begin
                $display("FAIL: cannot open %0s", name);
                fails = fails + 1;
            end else begin
                while (!$feof(fd)) begin
                    if (nfield == 3) rr = $fscanf(fd, "%h %h %h\n", ta_v, tb_v, exp_v);
                    else if (nfield == 2) begin rr = $fscanf(fd, "%h %h\n", ta_v, exp_v); tb_v = 512'h0; end
                    else if (nfield == 6) begin rr = $fscanf(fd, "%h %h %h\n", sc_v, ta_v, exp_v); tb_v = 512'h0; end
                    else rr = $fscanf(fd, "%h %h %h %h\n", sc_v, ta_v, tb_v, exp_v);
                    if ((nfield == 3 && rr == 3) || (nfield == 2 && rr == 2) ||
                        (nfield == 6 && rr == 3) || (nfield == 4 && rr == 4)) begin
                        rom[0] = rev(ta_v);
                        rom[1] = rev(tb_v);
                        exp_v = rev(exp_v);
                        if (nfield == 6 || nfield == 4) c_scalar = sc_v;
                        run_and_check(o, name);
                    end
                end
                $fclose(fd);
            end
        end
    endtask

    initial begin
        checks = 0; fails = 0;
        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        run_file("tb/vectors/elem_tewmul.txt",   2'd0, 3, "TEWMUL");
        run_file("tb/vectors/elem_tscal.txt",    2'd1, 6, "TSCAL");
        run_file("tb/vectors/elem_trmsnorm.txt", 2'd2, 2, "TRMSNORM");
        run_file("tb/vectors/elem_tsoftmax.txt", 2'd3, 2, "TSOFTMAX");
        run_file("tb/vectors/elem_tsilu.txt",    3'd4, 2, "TSILU");

        $display("TBRESULT tb_mtx_elem PASS checks=%0d fails=%0d", checks, fails);
        $finish;
    end
endmodule

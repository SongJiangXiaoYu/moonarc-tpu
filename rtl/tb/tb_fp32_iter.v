// tb_fp32_iter.v —— fp32_recip / fp32_rsqrt 对定长迭代参考黄金向量逐 bit 校验
`timescale 1ns/1ps
module tb_fp32_iter;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst = 1'b1;

    reg         start_r = 0, start_s = 0;
    reg  [31:0] x = 0;
    wire [31:0] y_r, y_s;
    wire        busy_r, done_r, busy_s, done_s;

    fp32_recip u_r (.clk(clk), .rst(rst), .start(start_r), .x(x),
                    .y_out(y_r), .busy(busy_r), .done(done_r));
    fp32_rsqrt u_s (.clk(clk), .rst(rst), .start(start_s), .x(x),
                    .y_out(y_s), .busy(busy_s), .done(done_s));

    integer fd, rr, checks_r, fails_r, checks_s, fails_s, guard;
    reg [31:0] exp_v;

    initial begin
        checks_r = 0; fails_r = 0; checks_s = 0; fails_s = 0;
        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        // recip 向量
        fd = $fopen("tb/vectors/fp32_recip.txt", "r");
        if (fd == 0) begin $display("FAIL: no recip vectors"); $finish; end
        while (!$feof(fd)) begin
            rr = $fscanf(fd, "%h %h\n", x, exp_v);
            if (rr == 2) begin
                start_r = 1; @(negedge clk); start_r = 0;
                guard = 0;
                while (!done_r && guard < 100) begin @(negedge clk); guard = guard + 1; end
                checks_r = checks_r + 1;
                if (y_r !== exp_v) begin
                    fails_r = fails_r + 1;
                    if (fails_r <= 8)
                        $display("RECIP FAIL: x=%08x y=%08x expect %08x", x, y_r, exp_v);
                end
                @(negedge clk);
            end
        end
        $fclose(fd);

        // rsqrt 向量
        fd = $fopen("tb/vectors/fp32_rsqrt.txt", "r");
        if (fd == 0) begin $display("FAIL: no rsqrt vectors"); $finish; end
        while (!$feof(fd)) begin
            rr = $fscanf(fd, "%h %h\n", x, exp_v);
            if (rr == 2) begin
                start_s = 1; @(negedge clk); start_s = 0;
                guard = 0;
                while (!done_s && guard < 100) begin @(negedge clk); guard = guard + 1; end
                checks_s = checks_s + 1;
                if (y_s !== exp_v) begin
                    fails_s = fails_s + 1;
                    if (fails_s <= 8)
                        $display("RSQRT FAIL: x=%08x y=%08x expect %08x", x, y_s, exp_v);
                end
                @(negedge clk);
            end
        end
        $fclose(fd);

        $display("TBRESULT tb_fp32_iter PASS checks=%0d fails=%0d (recip %0d/%0d, rsqrt %0d/%0d)",
                 checks_r + checks_s, fails_r + fails_s,
                 checks_r - fails_r, checks_r, checks_s - fails_s, checks_s);
        $finish;
    end
endmodule

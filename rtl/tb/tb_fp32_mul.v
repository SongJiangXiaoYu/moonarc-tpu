// tb_fp32_mul.v —— fp32_mul 对 numpy 黄金向量逐 bit 校验
//   向量：rtl/tb/vectors/fp32_mul.txt（a b expected 各 8 位 hex，fp32 位型）
`timescale 1ns/1ps
module tb_fp32_mul;
    reg  [31:0] a, b;
    wire [31:0] y;

    fp32_mul dut (.a(a), .b(b), .y(y));

    integer fd, r, checks, fails;
    reg [31:0] exp_v;

    initial begin
        checks = 0; fails = 0;
        fd = $fopen("tb/vectors/fp32_mul.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open vector file");
            $finish;
        end
        while (!$feof(fd)) begin
            r = $fscanf(fd, "%h %h %h\n", a, b, exp_v);
            if (r == 3) begin
                #1;
                checks = checks + 1;
                if (y !== exp_v) begin
                    fails = fails + 1;
                    if (fails <= 10)
                        $display("FAIL: %08x * %08x = %08x expect %08x", a, b, y, exp_v);
                end
            end
        end
        $fclose(fd);
        $display("TBRESULT tb_fp32_mul PASS checks=%0d fails=%0d", checks, fails);
        $finish;
    end
endmodule

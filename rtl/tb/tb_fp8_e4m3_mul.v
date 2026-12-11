// tb_fp8_e4m3_mul.v —— FP8 E4M3 乘法器测试平台（对照黄金向量逐 bit 比对）
`timescale 1ns/1ps
module tb_fp8_e4m3_mul;
    reg  [7:0]  va [0:65535];
    reg  [7:0]  vb [0:65535];
    reg  [31:0] vexp [0:65535];
    reg  [7:0]  a, b;
    wire [31:0] p;
    integer i, npass, nfail;

    fp8_e4m3_mul dut (.a(a), .b(b), .p(p));

    initial begin
        npass = 0;
        nfail = 0;
        $readmemh("tb/vectors/mul_a.txt", va);
        $readmemh("tb/vectors/mul_b.txt", vb);
        $readmemh("tb/vectors/mul_exp.txt", vexp);
        for (i = 0; i < 65536; i = i + 1) begin
            if ((^va[i]) === 1'bx) begin
                i = 65536;      // 向量用尽，退出
            end else begin
                a = va[i];
                b = vb[i];
                #1;
                if (p === vexp[i]) begin
                    npass = npass + 1;
                end else begin
                    nfail = nfail + 1;
                    if (nfail <= 10)
                        $display("FAIL mul[%0d]: a=%h b=%h got=%h exp=%h", i, a, b, p, vexp[i]);
                end
            end
        end
        $display("tb_fp8_e4m3_mul: %0d checks, %0d fails", npass, nfail);
        if (nfail == 0)
            $display("TBRESULT tb_fp8_e4m3_mul PASS checks=%0d fails=0", npass);
        else
            $display("TBRESULT tb_fp8_e4m3_mul FAIL checks=%0d fails=%0d", npass, nfail);
        $finish;
    end
endmodule

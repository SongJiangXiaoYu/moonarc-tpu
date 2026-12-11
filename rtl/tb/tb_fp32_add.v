// tb_fp32_add.v —— FP32 加法器测试平台（RNE，对照黄金向量逐 bit 比对）
`timescale 1ns/1ps
module tb_fp32_add;
    reg  [31:0] va [0:4095];
    reg  [31:0] vb [0:4095];
    reg  [31:0] vexp [0:4095];
    reg  [31:0] a, b;
    wire [31:0] y;
    integer i, npass, nfail;

    fp32_add dut (.a(a), .b(b), .y(y));

    initial begin
        npass = 0;
        nfail = 0;
        $readmemh("tb/vectors/add_a.txt", va);
        $readmemh("tb/vectors/add_b.txt", vb);
        $readmemh("tb/vectors/add_exp.txt", vexp);
        for (i = 0; i < 4096; i = i + 1) begin
            if ((^va[i]) === 1'bx) begin
                i = 4096;
            end else begin
                a = va[i];
                b = vb[i];
                #1;
                if (y === vexp[i]) begin
                    npass = npass + 1;
                end else begin
                    nfail = nfail + 1;
                    if (nfail <= 10)
                        $display("FAIL add[%0d]: a=%h b=%h got=%h exp=%h", i, a, b, y, vexp[i]);
                end
            end
        end
        $display("tb_fp32_add: %0d checks, %0d fails", npass, nfail);
        if (nfail == 0)
            $display("TBRESULT tb_fp32_add PASS checks=%0d fails=0", npass);
        else
            $display("TBRESULT tb_fp32_add FAIL checks=%0d fails=%0d", npass, nfail);
        $finish;
    end
endmodule

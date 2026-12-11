// tb_fp32_to_fp8.v —— FP32->E4M3 转换测试平台（RNE/饱和/NaN，逐 bit 比对）
`timescale 1ns/1ps
module tb_fp32_to_fp8;
    reg  [31:0] vx [0:4095];
    reg  [7:0]  vy [0:4095];
    reg  [31:0] x;
    wire [7:0]  y;
    integer i, npass, nfail;

    fp32_to_fp8 dut (.x(x), .y(y));

    initial begin
        npass = 0;
        nfail = 0;
        $readmemh("tb/vectors/cnv_x.txt", vx);
        $readmemh("tb/vectors/cnv_exp.txt", vy);
        for (i = 0; i < 4096; i = i + 1) begin
            if ((^vx[i]) === 1'bx) begin
                i = 4096;
            end else begin
                x = vx[i];
                #1;
                if (y === vy[i]) begin
                    npass = npass + 1;
                end else begin
                    nfail = nfail + 1;
                    if (nfail <= 10)
                        $display("FAIL cnv[%0d]: x=%h got=%h exp=%h", i, x, y, vy[i]);
                end
            end
        end
        $display("tb_fp32_to_fp8: %0d checks, %0d fails", npass, nfail);
        if (nfail == 0)
            $display("TBRESULT tb_fp32_to_fp8 PASS checks=%0d fails=0", npass);
        else
            $display("TBRESULT tb_fp32_to_fp8 FAIL checks=%0d fails=%0d", npass, nfail);
        $finish;
    end
endmodule

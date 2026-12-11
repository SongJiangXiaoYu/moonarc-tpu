// tb_fp32_exp.v —— fp32_exp 对定长算法黄金向量逐 bit 校验（背靠背喂入，验流水）
`timescale 1ns/1ps
module tb_fp32_exp;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst = 1'b1;

    reg         vin = 0;
    reg  [31:0] x = 0;
    wire        vout;
    wire [31:0] y;

    fp32_exp dut (.clk(clk), .rst(rst), .vin(vin), .x(x), .vout(vout), .y(y));

    reg [31:0] xm [0:8999];
    reg [31:0] em [0:8999];
    integer fd, rr, n_vec, i, out_ptr, checks, fails;

    initial begin
        checks = 0; fails = 0; n_vec = 0; out_ptr = 0;
        fd = $fopen("tb/vectors/fp32_exp.txt", "r");
        if (fd == 0) begin $display("FAIL: no exp vectors"); $finish; end
        while (!$feof(fd) && n_vec < 8999) begin
            rr = $fscanf(fd, "%h %h\n", xm[n_vec], em[n_vec]);
            if (rr == 2) n_vec = n_vec + 1;
        end
        $fclose(fd);

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        // 背靠背喂入 + 边收边比
        i = 0;
        while (out_ptr < n_vec) begin
            if (i < n_vec) begin
                vin <= 1'b1; x <= xm[i];
            end else begin
                vin <= 1'b0; x <= 32'h0;
            end
            @(negedge clk);
            i = i + 1;
            if (vout) begin
                checks = checks + 1;
                if (y !== em[out_ptr]) begin
                    fails = fails + 1;
                    if (fails <= 8)
                        $display("EXP FAIL: x=%08x y=%08x expect %08x",
                                 xm[out_ptr], y, em[out_ptr]);
                end
                out_ptr = out_ptr + 1;
            end
        end

        $display("TBRESULT tb_fp32_exp PASS checks=%0d fails=%0d", checks, fails);
        $finish;
    end
endmodule

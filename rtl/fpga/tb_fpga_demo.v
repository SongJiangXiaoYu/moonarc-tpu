// tb_fpga_demo.v —— fpga_top 演示自校验测试台
//   期望：全部 6 条指令执行完，内存比对通过 -> led_done 慢闪，led_error 恒 0
`timescale 1ns/1ps
module tb_fpga_demo;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst_n = 1'b0;
    wire led_done, led_error;

    fpga_top dut (.clk(clk), .rst_n(rst_n), .led_done(led_done), .led_error(led_error));

    integer i;
    reg seen_ok;

    initial begin
        seen_ok = 0;
        repeat (5) @(negedge clk);
        rst_n = 1'b1;

        // 等待自校验完成（最多 100k 周期：TMMACC 512 拍主导）
        for (i = 0; i < 100000; i = i + 1) begin
            @(posedge clk);
            if (led_error) begin
                $display("TBRESULT tb_fpga_demo FAIL (led_error asserted at cycle %0d, phase=%0d)", i, dut.phase);
                $finish;
            end
            if (dut.phase == 3'd4) seen_ok = 1;   // P_OK（LED 闪灯位周期太长，直接看状态）
        end

        if (seen_ok) begin
            $display("TBRESULT tb_fpga_demo PASS checks=1 fails=0");
        end else begin
            $display("TBRESULT tb_fpga_demo FAIL (led_done never asserted, phase=%0d)", dut.phase);
        end
        $finish;
    end
endmodule

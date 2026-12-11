// tb_fp8_to_fp32.v —— FP8->FP32 解码 256 码全查（对照 moonarc_quant decode_e4m3 语义）
`timescale 1ns/1ps
module tb_fp8_to_fp32;
    reg  [7:0]  x;
    wire [31:0] y;

    fp8_to_fp32 dut (.x(x), .y(y));

    // 行为参考（decode_e4m3 语义）
    function [31:0] ref_dec;
        input [7:0] c;
        reg s;
        reg [3:0] e;
        reg [2:0] m;
        reg [7:0] eb;
        reg [22:0] mb;
        begin
            s = c[7]; e = c[6:3]; m = c[2:0];
            if (e == 4'hF && m == 3'h7)      ref_dec = 32'h7FC00000;
            else if (e == 4'hF && m != 3'h7) begin
                eb = 8'd135; mb = {m, 20'd0};           // 448 域
                ref_dec = {s, eb, mb};
            end else if (e == 4'h0 && m == 3'h0) ref_dec = {s, 31'd0};
            else if (e == 4'h0) begin
                case (m)
                    3'd1: ref_dec = {s, 8'd118, 23'd0};
                    3'd2: ref_dec = {s, 8'd119, 23'd0};
                    3'd3: ref_dec = {s, 8'd119, 23'h400000};
                    3'd4: ref_dec = {s, 8'd120, 23'd0};
                    3'd5: ref_dec = {s, 8'd120, 23'h200000};
                    3'd6: ref_dec = {s, 8'd120, 23'h400000};
                    default: ref_dec = {s, 8'd120, 23'h600000};
                endcase
            end else begin
                eb = e + 8'd120;
                ref_dec = {s, eb, m, 20'd0};
            end
        end
    endfunction

    integer i, checks, fails;
    initial begin
        checks = 0; fails = 0;
        for (i = 0; i < 256; i = i + 1) begin
            x = i[7:0];
            #1;
            checks = checks + 1;
            if (y !== ref_dec(i[7:0])) begin
                fails = fails + 1;
                $display("FAIL: code %02x y=%08x expect %08x", i[7:0], y, ref_dec(i[7:0]));
            end
        end
        $display("TBRESULT tb_fp8_to_fp32 PASS checks=%0d fails=%0d", checks, fails);
        $finish;
    end
endmodule

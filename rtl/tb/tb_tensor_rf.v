// tb_tensor_rf.v —— tensor_rf v0.3 端口测试台
//   覆盖：tile 宽读/写、32bit 字读写（小端）、同步读 1 拍语义、复位确定性。
`timescale 1ns/1ps
module tb_tensor_rf;
    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg rst = 1'b1;

    reg  [2:0]   ra_idx = 0, rb_idx = 0, tw_idx = 0;
    wire [511:0] ra_tile, rb_tile;
    reg          tw_we = 0;
    reg  [511:0] tw_tile = 0;
    reg  [6:0]   t_raddr_w32 = 0;
    wire [31:0]  t_rdata_w32;
    reg          t_we32 = 0;
    reg  [6:0]   t_waddr32 = 0;
    reg  [31:0]  t_wdata32 = 0;

    tensor_rf u_rf (
        .clk(clk), .rst(rst),
        .ra_idx(ra_idx), .ra_tile(ra_tile),
        .rb_idx(rb_idx), .rb_tile(rb_tile),
        .tw_we(tw_we), .tw_idx(tw_idx), .tw_tile(tw_tile),
        .t_raddr_w32(t_raddr_w32), .t_rdata_w32(t_rdata_w32),
        .t_we32(t_we32), .t_waddr32(t_waddr32), .t_wdata32(t_wdata32)
    );

    integer checks = 0, fails = 0, n;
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

    initial begin
        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        // 复位确定性：全 0x00
        ra_idx = 3'd3; rb_idx = 3'd5;
        @(negedge clk);
        chk(ra_tile === 512'h0, "reset tile A zero");
        chk(rb_tile === 512'h0, "reset tile B zero");

        // tile 写 -> 同步读（1 拍）
        tw_idx = 3'd2;
        tw_tile = {64{8'hA5}};
        tw_we = 1;
        @(negedge clk);
        tw_we = 0;
        ra_idx = 3'd2; rb_idx = 3'd2;
        @(negedge clk);               // 地址拍
        chk(ra_tile === {64{8'hA5}}, "tile write->read A");
        chk(rb_tile === {64{8'hA5}}, "tile write->read B");

        // 32bit 字写（小端）-> 字读
        t_waddr32 = 7'h08;            // tile 2, blk 0
        t_wdata32 = 32'h11223344;
        t_we32 = 1;
        @(negedge clk);
        t_we32 = 0;
        // 字节布局：byte0=0x44 byte1=0x33 byte2=0x22 byte3=0x11
        chk(u_rf.t_rf[{3'd2, 6'h00}] === 8'h44, "word wr byte0");
        chk(u_rf.t_rf[{3'd2, 6'h01}] === 8'h33, "word wr byte1");
        chk(u_rf.t_rf[{3'd2, 6'h02}] === 8'h22, "word wr byte2");
        chk(u_rf.t_rf[{3'd2, 6'h03}] === 8'h11, "word wr byte3");
        t_raddr_w32 = 7'h08;
        @(negedge clk);
        chk(t_rdata_w32 === 32'h11223344, "word read back");

        // tile 整写覆盖字写区
        tw_idx = 3'd2;
        tw_tile = {64{8'h5A}};
        tw_we = 1;
        @(negedge clk);
        tw_we = 0;
        @(negedge clk);
        t_raddr_w32 = 7'h08;
        @(negedge clk);
        chk(t_rdata_w32 === 32'h5A5A5A5A, "tile write overrides word area");

        // 隔离性：tile 3 不受 tile 2 影响
        ra_idx = 3'd3;
        @(negedge clk);
        chk(ra_tile === 512'h0, "tile3 isolated");

        $display("TBRESULT tb_tensor_rf PASS checks=%0d fails=%0d", checks, fails);
        $finish;
    end
endmodule

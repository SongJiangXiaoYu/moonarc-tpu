// tensor_rf.v —— 张量寄存器堆（v0.3 脉动阵列版）
//   T0-T7 : 8 x 64B FP8 E4M3（8x8 行主序，字节寻址 {t_idx[2:0], eaddr[5:0]}）
//   C0-C3 累加器状态已移入 mtx_array（lane 内常驻），本模块不再含 c_rf。
// 端口（v0.3 起 tile 宽端口化，供脉动阵列整 tile 存取）：
//   * 两个 tile 读口 ra/rb（512bit，同步读 1 拍）—— TMMACC/TADD 操作数
//   * 一个 tile 写口 tw（512bit，1 拍整 tile）—— TADD/TCONV 结果
//   * 一个 32bit 读口（TSTORE，小端 4 字节/字，同步读 1 拍）
//   * 一个 32bit 写口（TLOAD）
// 语义不变：字节地址布局与 v0.1 完全一致；同步读语义同 v0.1.1
// （地址在第 n 拍给出，数据在第 n+1 拍可用，取第 n 拍沿前的数组状态）。
// 复位：同步确定性复位 T 全 0x00（E4M3 的 +0.0），与 ISA 模拟器初始态一致。
module tensor_rf (
    input             clk,
    input             rst,
    // tile 读口（同步）
    input      [2:0]   ra_idx,
    output     [511:0] ra_tile,
    input      [2:0]   rb_idx,
    output     [511:0] rb_tile,
    // tile 写口（整 tile）
    input             tw_we,
    input      [2:0]   tw_idx,
    input      [511:0] tw_tile,
    // 32bit 字读口（TSTORE：{t_idx[2:0], blk[3:0]}）
    input      [6:0]  t_raddr_w32,
    output     [31:0] t_rdata_w32,
    // 32bit 字写口（TLOAD）
    input             t_we32,
    input      [6:0]  t_waddr32,
    input      [31:0] t_wdata32
);
    reg [7:0] t_rf [0:511];
    integer n, b;

    // 同步读寄存器（v0.1.1 语义：1 拍延迟）
    reg [511:0] ra_tile_r, rb_tile_r;
    reg [31:0]  t_rdata_w32_r;

    assign ra_tile = ra_tile_r;
    assign rb_tile = rb_tile_r;
    assign t_rdata_w32 = t_rdata_w32_r;

    always @(posedge clk) begin
        // tile 读：byte n = 行主序 eaddr n（{idx[2:0], n[5:0]}）
        for (b = 0; b < 64; b = b + 1) begin
            ra_tile_r[b*8 +: 8] <= t_rf[{ra_idx, b[5:0]}];
            rb_tile_r[b*8 +: 8] <= t_rf[{rb_idx, b[5:0]}];
        end
        // 32bit 字读（TSTORE，小端）
        t_rdata_w32_r <= {t_rf[{t_raddr_w32[6:4], t_raddr_w32[3:0], 2'b11}],
                          t_rf[{t_raddr_w32[6:4], t_raddr_w32[3:0], 2'b10}],
                          t_rf[{t_raddr_w32[6:4], t_raddr_w32[3:0], 2'b01}],
                          t_rf[{t_raddr_w32[6:4], t_raddr_w32[3:0], 2'b00}]};
    end

    // 写口 + 同步确定性复位
    always @(posedge clk) begin
        if (rst) begin
            for (n = 0; n < 512; n = n + 1)
                t_rf[n] <= 8'h00;
            ra_tile_r <= 512'h0;
            rb_tile_r <= 512'h0;
            t_rdata_w32_r <= 32'h0;
        end else begin
            if (t_we32) begin
                t_rf[{t_waddr32[6:4], t_waddr32[3:0], 2'b00}] <= t_wdata32[7:0];
                t_rf[{t_waddr32[6:4], t_waddr32[3:0], 2'b01}] <= t_wdata32[15:8];
                t_rf[{t_waddr32[6:4], t_waddr32[3:0], 2'b10}] <= t_wdata32[23:16];
                t_rf[{t_waddr32[6:4], t_waddr32[3:0], 2'b11}] <= t_wdata32[31:24];
            end
            if (tw_we) begin
                for (b = 0; b < 64; b = b + 1)
                    t_rf[{tw_idx, b[5:0]}] <= tw_tile[b*8 +: 8];
            end
        end
    end
endmodule

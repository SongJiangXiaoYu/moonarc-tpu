// fp32_recip.v —— FP32 倒数（ISA v0.2 2.1.2 定长迭代：种子表 + 3 次 NR）
//   y := RNE(y x RNE(2.0 - RNE(x x y)))，每步 FP32 RNE（fp32_mul/fp32_add 实现）。
//   握手：start 1 拍脉冲 -> busy -> done 1 拍脉冲，y_out 与 done 同拍有效。
module fp32_recip (
    input         clk,
    input         rst,
    input         start,
    input  [31:0] x,
    output reg [31:0] y_out,
    output reg    busy,
    output reg    done
);
    reg [31:0] xr, yr, t1_r;
    reg [2:0]  it;
    reg [1:0]  st;                 // 0=IDLE 1=ITER 2=FIN
    reg [1:0]  sub;                // 迭代内步骤

    // 组合算子
    wire [31:0] mul_ab, mul_ab2, add_r;
    fp32_mul m1 (.a(xr), .b(yr), .y(mul_ab));      // x*y
    fp32_add a1 (.a(32'h40000000), .b({~t1_r[31], t1_r[30:0]}), .y(add_r)); // 2.0 - t1
    fp32_mul m2 (.a(yr), .b(t1_r), .y(mul_ab2));   // y * (2 - x*y)（t1_r 此时存差值）

    // 种子与特例
    wire        sgn = x[31];
    wire [7:0]  xe = x[30:23];
    wire [22:0] xm = x[22:0];
    wire x_zero = (xe == 8'd0) && (xm == 23'd0);
    wire x_inf  = (xe == 8'hFF) && (xm == 23'd0);
    wire x_nan  = (xe == 8'hFF) && (xm != 23'd0);

    // 规格化部件
    wire [5:0] z = (xe != 8'd0) ? 6'd0 : (
        xm[22] ? 6'd1 : xm[21] ? 6'd2 : xm[20] ? 6'd3 : xm[19] ? 6'd4 :
        xm[18] ? 6'd5 : xm[17] ? 6'd6 : xm[16] ? 6'd7 : xm[15] ? 6'd8 :
        xm[14] ? 6'd9 : xm[13] ? 6'd10 : xm[12] ? 6'd11 : xm[11] ? 6'd12 :
        xm[10] ? 6'd13 : xm[9] ? 6'd14 : xm[8] ? 6'd15 : xm[7] ? 6'd16 :
        xm[6] ? 6'd17 : xm[5] ? 6'd18 : xm[4] ? 6'd19 : xm[3] ? 6'd20 :
        xm[2] ? 6'd21 : xm[1] ? 6'd22 : 6'd23);
    wire [22:0] mn = (xe != 8'd0) ? xm : (xm << z);
    wire signed [11:0] Ey = (xe != 8'd0) ? ($signed({4'd0, xe}) - 12'sd127)
                                         : (-12'sd126 - $signed({6'd0, z}));
    wire [1:0] idx = mn[22:21];
    wire [31:0] seed_c = (idx == 2'd0) ? 32'h3F800000 :
                         (idx == 2'd1) ? 32'h3F4CCCCD :
                         (idx == 2'd2) ? 32'h3F266666 : 32'h3F147AE1;
    wire [31:0] seed_y;
    wire signed [12:0] n_seed = -$signed({{1{Ey[11]}}, Ey});
    fp32_scale2 u_seed (.y(seed_c), .n(n_seed), .out(seed_y));

    always @(posedge clk) begin
        if (rst) begin
            st <= 2'd0; busy <= 1'b0; done <= 1'b0;
            y_out <= 32'h0; xr <= 32'h0; yr <= 32'h0; t1_r <= 32'h0;
            it <= 3'd0; sub <= 2'd0;
        end else begin
            done <= 1'b0;
            case (st)
                2'd0: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        xr <= x;
                        if (x_nan) begin
                            y_out <= 32'h7FC00000; st <= 2'd2;
                        end else if (x_zero) begin
                            y_out <= {sgn, 8'hFF, 23'd0}; st <= 2'd2;
                        end else if (x_inf) begin
                            y_out <= {sgn, 31'd0}; st <= 2'd2;
                        end else begin
                            yr <= seed_y;
                            it <= 3'd0; sub <= 2'd0;
                            st <= 2'd1;
                        end
                    end
                end

                2'd1: begin                          // 迭代：sub 0=x*y 1=2-t 2=y*t
                    case (sub)
                        2'd0: begin t1_r <= mul_ab; sub <= 2'd1; end
                        2'd1: begin t1_r <= add_r;  sub <= 2'd2; end
                        default: begin
                            yr <= mul_ab2;
                            sub <= 2'd0;
                            if (it == 3'd2) begin
                                y_out <= mul_ab2;   // 最终迭代结果（特例路径不受影响）
                                st <= 2'd2;
                            end else it <= it + 3'd1;
                        end
                    endcase
                end

                2'd2: begin
                    st <= 2'd0;
                    done <= 1'b1;
                end

                default: st <= 2'd0;
            endcase
        end
    end
endmodule

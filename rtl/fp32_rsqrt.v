// fp32_rsqrt.v —— FP32 平方根倒数（ISA v0.2 2.1.2 定长迭代：种子 + 3 次 NR）
//   y := RNE(y x RNE(1.5 - RNE(0.5 x RNE(RNE(x x y) x y))))
//   握手同 fp32_recip。
module fp32_rsqrt (
    input         clk,
    input         rst,
    input         start,
    input  [31:0] x,
    output reg [31:0] y_out,
    output reg    busy,
    output reg    done
);
    reg [31:0] xr, yr, t1_r, t2_r, t3_r;
    reg [2:0]  it;
    reg [1:0]  st;
    reg [2:0]  sub;                // 0=x*y 1=t1*y 2=0.5*t2 3=1.5-t3 4=y*t4

    wire [31:0] mul_xy, mul_yy, mul_half, add_r, mul_fin;
    fp32_mul m1 (.a(xr), .b(yr), .y(mul_xy));          // x*y
    fp32_mul m2 (.a(t1_r), .b(yr), .y(mul_yy));        // (x*y)*y
    fp32_mul m3 (.a(32'h3F000000), .b(t2_r), .y(mul_half)); // 0.5*t2
    fp32_add a1 (.a(32'h3FC00000), .b({~t3_r[31], t3_r[30:0]}), .y(add_r)); // 1.5-t3
    fp32_mul m4 (.a(yr), .b(t3_r), .y(mul_fin));       // y*t4（t3_r 复用存 t4）

    wire        sgn = x[31];
    wire [7:0]  xe = x[30:23];
    wire [22:0] xm = x[22:0];
    wire x_zero = (xe == 8'd0) && (xm == 23'd0);
    wire x_inf  = (xe == 8'hFF) && (xm == 23'd0);
    wire x_nan  = (xe == 8'hFF) && (xm != 23'd0);

    wire [5:0] z = (xe != 8'd0) ? 6'd0 : (
        xm[22] ? 6'd1 : xm[21] ? 6'd2 : xm[20] ? 6'd3 : xm[19] ? 6'd4 :
        xm[18] ? 6'd5 : xm[17] ? 6'd6 : xm[16] ? 6'd7 : xm[15] ? 6'd8 :
        xm[14] ? 6'd9 : xm[13] ? 6'd10 : xm[12] ? 6'd11 : xm[11] ? 6'd12 :
        xm[10] ? 6'd13 : xm[9] ? 6'd14 : xm[8] ? 6'd15 : xm[7] ? 6'd16 :
        xm[6] ? 6'd17 : xm[5] ? 6'd18 : xm[4] ? 6'd19 : xm[3] ? 6'd20 :
        xm[2] ? 6'd21 : xm[1] ? 6'd22 : 6'd23);
    wire signed [11:0] Ey = (xe != 8'd0) ? ($signed({4'd0, xe}) - 12'sd127)
                                         : (-12'sd126 - $signed({6'd0, z}));
    wire signed [11:0] q = Ey >>> 1;                   // floor(E/2)（算术右移）
    wire [31:0] seed_y;
    wire signed [12:0] n_seed = -$signed({{1{q[11]}}, q});
    fp32_scale2 u_seed (.y(32'h3F800000), .n(n_seed), .out(seed_y));

    always @(posedge clk) begin
        if (rst) begin
            st <= 2'd0; busy <= 1'b0; done <= 1'b0;
            y_out <= 32'h0; xr <= 32'h0; yr <= 32'h0;
            t1_r <= 32'h0; t2_r <= 32'h0; t3_r <= 32'h0;
            it <= 3'd0; sub <= 3'd0;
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
                            y_out <= 32'h7F800000; st <= 2'd2;    // +0 -> +INF
                        end else if (sgn) begin
                            y_out <= 32'h7FC00000; st <= 2'd2;    // x < 0 -> NaN
                        end else if (x_inf) begin
                            y_out <= 32'h00000000; st <= 2'd2;    // +INF -> +0
                        end else begin
                            yr <= seed_y;
                            it <= 3'd0; sub <= 3'd0;
                            st <= 2'd1;
                        end
                    end
                end

                2'd1: begin
                    case (sub)
                        3'd0: begin t1_r <= mul_xy;   sub <= 3'd1; end
                        3'd1: begin t2_r <= mul_yy;   sub <= 3'd2; end
                        3'd2: begin t3_r <= mul_half; sub <= 3'd3; end
                        3'd3: begin t3_r <= add_r;    sub <= 3'd4; end  // t3_r 复用存 t4
                        default: begin
                            yr <= mul_fin;
                            sub <= 3'd0;
                            if (it == 3'd2) begin
                                y_out <= mul_fin;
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

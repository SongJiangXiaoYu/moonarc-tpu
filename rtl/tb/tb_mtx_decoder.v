// tb_mtx_decoder.v —— funct3 译码测试平台（v0.2：6+4 条合法 + 全空间非法扫描）
`timescale 1ns/1ps
module tb_mtx_decoder;
    reg  [2:0] funct3;
    reg  [6:0] funct7;
    wire op_tmmacc, op_tzero, op_tconv, op_tload, op_tstore, op_tadd;
    wire op_tewmul, op_trmsnorm, op_tsoftmax, op_tscal, op_tsilu, illegal;
    integer npass, nfail, i, j, onehot;
    reg exp_illegal;
    reg [10:0] exp_oh;         // 期望独热（与输出对应序）

    mtx_decoder dut (
        .funct3(funct3), .funct7(funct7),
        .op_tmmacc(op_tmmacc), .op_tzero(op_tzero), .op_tconv(op_tconv),
        .op_tload(op_tload), .op_tstore(op_tstore), .op_tadd(op_tadd),
        .op_tewmul(op_tewmul), .op_trmsnorm(op_trmsnorm),
        .op_tsoftmax(op_tsoftmax), .op_tscal(op_tscal), .op_tsilu(op_tsilu),
        .illegal(illegal)
    );

    initial begin
        npass = 0; nfail = 0;

        // 全空间扫描：funct3 x funct7，期望按 ISA v0.2 §2 编码表
        for (i = 0; i < 8; i = i + 1)
            for (j = 0; j < 128; j = j + 1) begin
                funct3 = i[2:0];
                funct7 = j[6:0];
                #1;
                exp_illegal = 1'b1;
                exp_oh = 10'h0;
                case (i)
                    0: if (j == 0) begin exp_illegal = 0; exp_oh[0] = 1; end
                    1: if (j == 0) begin exp_illegal = 0; exp_oh[1] = 1; end
                    2: if (j == 0) begin exp_illegal = 0; exp_oh[2] = 1; end
                    3: begin exp_illegal = 0; exp_oh[3] = 1; end          // TLOAD I 型忽略 f7
                    4: begin exp_illegal = 0; exp_oh[4] = 1; end          // TSTORE S 型忽略 f7
                    5: if (j == 0) begin exp_illegal = 0; exp_oh[5] = 1; end
                    6: if (j == 0) begin exp_illegal = 0; exp_oh[6] = 1; end   // TEWMUL
                       else if (j == 1) begin exp_illegal = 0; exp_oh[7] = 1; end // TRMSNORM
                       else if (j == 2) begin exp_illegal = 0; exp_oh[8] = 1; end // TSOFTMAX
                    7: if (j == 0) begin exp_illegal = 0; exp_oh[9] = 1; end   // TSCAL
                       else if (j == 1) begin exp_illegal = 0; exp_oh[10] = 1; end // TSILU
                endcase

                if (illegal !== exp_illegal) begin
                    nfail = nfail + 1;
                    if (nfail <= 8)
                        $display("FAIL illegal=%b expect %b (f3=%0d f7=%0d)", illegal, exp_illegal, i, j);
                end else begin
                    onehot = (op_tmmacc  == exp_oh[0]) && (op_tzero    == exp_oh[1]) &&
                             (op_tconv   == exp_oh[2]) && (op_tload    == exp_oh[3]) &&
                             (op_tstore  == exp_oh[4]) && (op_tadd     == exp_oh[5]) &&
                             (op_tewmul  == exp_oh[6]) && (op_trmsnorm == exp_oh[7]) &&
                             (op_tsoftmax== exp_oh[8]) && (op_tscal    == exp_oh[9]) &&
                             (op_tsilu   == exp_oh[10]);
                    if (!onehot) begin
                        nfail = nfail + 1;
                        if (nfail <= 8)
                            $display("FAIL outputs (f3=%0d f7=%0d) exp_oh=%b", i, j, exp_oh);
                    end
                end
                npass = npass + 1;
            end

        $display("tb_mtx_decoder: %0d checks, %0d fails", npass, nfail);
        if (nfail == 0)
            $display("TBRESULT tb_mtx_decoder PASS checks=%0d fails=0", npass);
        else
            $display("TBRESULT tb_mtx_decoder FAIL checks=%0d fails=%0d", npass, nfail);
        $finish;
    end
endmodule

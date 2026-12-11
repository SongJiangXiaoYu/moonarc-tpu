// mtx_decoder.v —— MTX 指令 funct3 译码（opcode = custom-0 = 0x0B）
//   v0.1：TMMACC 000  TZERO 001  TCONV 010  TLOAD 011  TSTORE 100  TADD 101
//   v0.2（CR-2026-001，ISA v0.2 §2）：funct3=110：funct7 0=TEWMUL(rs2=Tb)/1=TRMSNORM/2=TSOFTMAX
//     funct3=111：funct7 0=TSCAL(rs2=Cs)；其余 funct7 组合非法（trap/error）。
module mtx_decoder (
    input  [2:0] funct3,
    input  [6:0] funct7,
    output op_tmmacc,
    output op_tzero,
    output op_tconv,
    output op_tload,
    output op_tstore,
    output op_tadd,
    output op_tewmul,
    output op_trmsnorm,
    output op_tsoftmax,
    output op_tscal,
    output op_tsilu,
    output illegal
);
    // TLOAD(I 型)/TSTORE(S 型) 的 instr[31:25] 是立即数高位，不存在 funct7；
    // R 型（TMMACC/TZERO/TCONV/TADD）funct7 固定 0，非 0 -> 非法。
    wire imm_fmt = (funct3 == 3'b011) || (funct3 == 3'b100);
    wire is_110  = (funct3 == 3'b110);
    wire is_111  = (funct3 == 3'b111);
    wire v016 = ~(is_110 | is_111);
    wire f7_ok = (imm_fmt || (funct7 == 7'h00)) && v016;

    wire f110_ok = is_110 && ((funct7 == 7'd0) || (funct7 == 7'd1) || (funct7 == 7'd2));
    wire f111_ok = is_111 && ((funct7 == 7'd0) || (funct7 == 7'd1));

    assign illegal = !(f7_ok || f110_ok || f111_ok);

    assign op_tmmacc   = f7_ok && (funct3 == 3'b000);
    assign op_tzero    = f7_ok && (funct3 == 3'b001);
    assign op_tconv    = f7_ok && (funct3 == 3'b010);
    assign op_tload    = f7_ok && (funct3 == 3'b011);
    assign op_tstore   = f7_ok && (funct3 == 3'b100);
    assign op_tadd     = f7_ok && (funct3 == 3'b101);
    assign op_tewmul   = f110_ok && (funct7 == 7'd0);
    assign op_trmsnorm = f110_ok && (funct7 == 7'd1);
    assign op_tsoftmax = f110_ok && (funct7 == 7'd2);
    assign op_tscal    = f111_ok && (funct7 == 7'd0);
    assign op_tsilu    = f111_ok && (funct7 == 7'd1);
endmodule

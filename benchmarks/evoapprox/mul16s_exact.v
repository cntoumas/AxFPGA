// Exact mul16s (EvoApproxLib family multiplers/16x16_signed); the bound is the family's largest library WCE.
module mul16s_exact (
    input  signed [15:0] A,
    input  signed [15:0] B,
    (* axc_relax, axc_format="s32", axc_quality="wce<=2064384" *)
    output signed [31:0] O
);
    assign O = A * B;
endmodule

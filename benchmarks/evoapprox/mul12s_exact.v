// Exact mul12s (EvoApproxLib family multiplers/12x12_signed); the bound is the family's largest library WCE.
module mul12s_exact (
    input  signed [11:0] A,
    input  signed [11:0] B,
    (* axc_relax, axc_format="s24", axc_quality="wce<=129024" *)
    output signed [23:0] O
);
    assign O = A * B;
endmodule

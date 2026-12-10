// Exact mul8s (EvoApproxLib family multiplers/8x8_signed); the bound is the family's largest library WCE.
module mul8s_exact (
    input  signed [7:0] A,
    input  signed [7:0] B,
    (* axc_relax, axc_format="s16", axc_quality="wce<=8064" *)
    output signed [15:0] O
);
    assign O = A * B;
endmodule

// Exact mul8x6u (EvoApproxLib family multiplers/8x6_unsigned); the bound is the family's largest library WCE.
module mul8x6u_exact (
    input  [7:0] A,
    input  [5:0] B,
    (* axc_relax, axc_format="u14", axc_quality="wce<=16065" *)
    output [13:0] O
);
    assign O = A * B;
endmodule

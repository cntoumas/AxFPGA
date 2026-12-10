// Exact mul8x7u (EvoApproxLib family multiplers/8x7_unsigned); the bound is the family's largest library WCE.
module mul8x7u_exact (
    input  [7:0] A,
    input  [6:0] B,
    (* axc_relax, axc_format="u15", axc_quality="wce<=32385" *)
    output [14:0] O
);
    assign O = A * B;
endmodule

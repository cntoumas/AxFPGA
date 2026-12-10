// Exact mul8x2u (EvoApproxLib family multiplers/8x2_unsigned); the bound is the family's largest library WCE.
module mul8x2u_exact (
    input  [7:0] A,
    input  [1:0] B,
    (* axc_relax, axc_format="u10", axc_quality="wce<=765" *)
    output [9:0] O
);
    assign O = A * B;
endmodule

// Exact add16u (EvoApproxLib family adders/16_unsigned); the bound is the family's largest library WCE.
module add16u_exact (
    input  [15:0] A,
    input  [15:0] B,
    (* axc_relax, axc_format="u17", axc_quality="wce<=44805" *)
    output [16:0] O
);
    assign O = A + B;
endmodule

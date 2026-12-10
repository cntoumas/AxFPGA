// Exact add8u (EvoApproxLib family adders/8_unsigned); the bound is the family's largest library WCE.
module add8u_exact (
    input  [7:0] A,
    input  [7:0] B,
    (* axc_relax, axc_format="u9", axc_quality="wce<=258" *)
    output [8:0] O
);
    assign O = A + B;
endmodule

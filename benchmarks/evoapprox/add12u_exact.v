// Exact add12u (EvoApproxLib family adders/12_unsigned); the bound is the family's largest library WCE.
module add12u_exact (
    input  [11:0] A,
    input  [11:0] B,
    (* axc_relax, axc_format="u13", axc_quality="wce<=2048" *)
    output [12:0] O
);
    assign O = A + B;
endmodule

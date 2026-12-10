// Exact mul7u (EvoApproxLib family multiplers/7x7_unsigned); the bound is the family's largest library WCE.
module mul7u_exact (
    input  [6:0] A,
    input  [6:0] B,
    (* axc_relax, axc_format="u14", axc_quality="wce<=3121" *)
    output [13:0] O
);
    assign O = A * B;
endmodule

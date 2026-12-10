// Exact mul12u (EvoApproxLib family multiplers/12x12_unsigned); the bound is the family's largest library WCE.
module mul12u_exact (
    input  [11:0] A,
    input  [11:0] B,
    (* axc_relax, axc_format="u24", axc_quality="wce<=12574721" *)
    output [23:0] O
);
    assign O = A * B;
endmodule

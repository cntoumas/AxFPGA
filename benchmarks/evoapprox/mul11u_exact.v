// Exact mul11u (EvoApproxLib family multiplers/11x11_unsigned); the bound is the family's largest library WCE.
module mul11u_exact (
    input  [10:0] A,
    input  [10:0] B,
    (* axc_relax, axc_format="u22", axc_quality="wce<=252964" *)
    output [21:0] O
);
    assign O = A * B;
endmodule

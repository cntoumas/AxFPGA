// Exact mul8x4u (EvoApproxLib family multiplers/8x4_unsigned); the bound is the family's largest library WCE.
module mul8x4u_exact (
    input  [7:0] A,
    input  [3:0] B,
    (* axc_relax, axc_format="u12", axc_quality="wce<=3825" *)
    output [11:0] O
);
    assign O = A * B;
endmodule

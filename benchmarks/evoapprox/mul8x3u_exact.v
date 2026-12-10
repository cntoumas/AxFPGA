// Exact mul8x3u (EvoApproxLib family multiplers/8x3_unsigned); the bound is the family's largest library WCE.
module mul8x3u_exact (
    input  [7:0] A,
    input  [2:0] B,
    (* axc_relax, axc_format="u11", axc_quality="wce<=1785" *)
    output [10:0] O
);
    assign O = A * B;
endmodule

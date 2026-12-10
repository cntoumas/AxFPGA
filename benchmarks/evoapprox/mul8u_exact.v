// Exact mul8u (EvoApproxLib family multiplers/8x8_unsigned); the bound is the family's largest library WCE.
module mul8u_exact (
    input  [7:0] A,
    input  [7:0] B,
    (* axc_relax, axc_format="u16", axc_quality="wce<=65025" *)
    output [15:0] O
);
    assign O = A * B;
endmodule

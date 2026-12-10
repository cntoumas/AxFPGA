// Exact mul8x5u (EvoApproxLib family multiplers/8x5_unsigned); the bound is the family's largest library WCE.
module mul8x5u_exact (
    input  [7:0] A,
    input  [4:0] B,
    (* axc_relax, axc_format="u13", axc_quality="wce<=7905" *)
    output [12:0] O
);
    assign O = A * B;
endmodule

// Exact mul16u (EvoApproxLib family multiplers/16x16_unsigned); the bound is the family's largest library WCE.
module mul16u_exact (
    input  [15:0] A,
    input  [15:0] B,
    (* axc_relax, axc_format="u32", axc_quality="wce<=3221094401" *)
    output [31:0] O
);
    assign O = A * B;
endmodule

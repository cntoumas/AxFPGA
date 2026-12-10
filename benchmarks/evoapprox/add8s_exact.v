// Exact add8s (EvoApproxLib family adders/8_signed); the bound is the family's largest library WCE.
module add8s_exact (
    input  signed [7:0] A,
    input  signed [7:0] B,
    (* axc_relax, axc_format="s8w", axc_quality="wce<=128" *)
    output signed [7:0] O
);
    assign O = A + B;
endmodule

// Exact add8se (EvoApproxLib family adders/8_signed_extended); the bound is the family's largest library WCE.
module add8se_exact (
    input  signed [7:0] A,
    input  signed [7:0] B,
    (* axc_relax, axc_format="s9", axc_quality="wce<=128" *)
    output signed [8:0] O
);
    assign O = A + B;
endmodule

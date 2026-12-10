// Exact add16se (EvoApproxLib family adders/16_signed_extended); the bound is the family's largest library WCE.
module add16se_exact (
    input  signed [15:0] A,
    input  signed [15:0] B,
    (* axc_relax, axc_format="s17", axc_quality="wce<=86" *)
    output signed [16:0] O
);
    assign O = A + B;
endmodule

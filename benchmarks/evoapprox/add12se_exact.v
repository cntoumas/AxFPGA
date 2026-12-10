// Exact add12se (EvoApproxLib family adders/12_signed_extended); the bound is the family's largest library WCE.
module add12se_exact (
    input  signed [11:0] A,
    input  signed [11:0] B,
    (* axc_relax, axc_format="s13", axc_quality="wce<=86" *)
    output signed [12:0] O
);
    assign O = A + B;
endmodule

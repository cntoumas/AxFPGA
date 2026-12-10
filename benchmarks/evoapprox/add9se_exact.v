// Exact add9se (EvoApproxLib family adders/9_signed_extended); the bound is the family's largest library WCE.
module add9se_exact (
    input  signed [8:0] A,
    input  signed [8:0] B,
    (* axc_relax, axc_format="s10", axc_quality="wce<=254" *)
    output signed [9:0] O
);
    assign O = A + B;
endmodule

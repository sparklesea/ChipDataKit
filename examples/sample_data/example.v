// Minimal gate-level Sky130 netlist example.

module example (
    input a,
    input b,
    input c,
    output y
);

wire w1, w2;

sky130_fd_sc_hd__and2_1 U1 (.A(a), .B(b), .X(w1));
sky130_fd_sc_hd__inv_1 U2 (.A(c), .Y(w2));
sky130_fd_sc_hd__or2_1 U3 (.A(w1), .B(w2), .X(y));

endmodule

// Minimal combinational 4-bit ALU example for RTL diversity evaluation.

module alu_comb #(
    parameter WIDTH = 4
) (
    input  [WIDTH-1:0] a,
    input  [WIDTH-1:0] b,
    input  [2:0]       op,
    output reg [WIDTH-1:0] result,
    output reg             carry_out,
    output                 zero
);

wire [WIDTH:0] add_res = {1'b0, a} + {1'b0, b};
wire [WIDTH:0] sub_res = {1'b0, a} - {1'b0, b};

assign zero = (result == {WIDTH{1'b0}});

always @(*) begin
    result    = {WIDTH{1'b0}};
    carry_out = 1'b0;
    case (op)
        3'b000: begin
            result    = add_res[WIDTH-1:0];
            carry_out = add_res[WIDTH];
        end
        3'b001: begin
            result    = sub_res[WIDTH-1:0];
            carry_out = sub_res[WIDTH];
        end
        3'b010: result = a & b;
        3'b011: result = a | b;
        3'b100: result = a ^ b;
        3'b101: result = ~a;
        3'b110: result = (a < b) ? {{(WIDTH-1){1'b0}}, 1'b1} : {WIDTH{1'b0}};
        default: begin
            if (a == b)
                result = {WIDTH{1'b1}};
            else
                result = {WIDTH{1'b0}};
        end
    endcase
end

endmodule

// Minimal parameterized synchronous up/down counter with parallel load.

module counter_seq #(
    parameter WIDTH = 8
) (
    input                  clk,
    input                  rst_n,
    input                  en,
    input                  load,
    input                  up_down,
    input      [WIDTH-1:0] load_val,
    output reg [WIDTH-1:0] count,
    output                 overflow
);

wire at_max = (count == {WIDTH{1'b1}});
wire at_min = (count == {WIDTH{1'b0}});

assign overflow = en && ((up_down && at_max) || (!up_down && at_min));

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        count <= {WIDTH{1'b0}};
    end else if (load) begin
        count <= load_val;
    end else if (en) begin
        if (up_down)
            count <= count + 1'b1;
        else
            count <= count - 1'b1;
    end
end

endmodule

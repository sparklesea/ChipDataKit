// Minimal parameterized synchronous FIFO controller with pointer and flag logic.

module fifo_ctrl #(
    parameter DEPTH = 16,
    parameter ADDR_W = 4,
    parameter DATA_W = 8
) (
    input                   clk,
    input                   rst_n,
    input                   wr_en,
    input                   rd_en,
    input      [DATA_W-1:0] wr_data,
    output reg [DATA_W-1:0] rd_data,
    output                  full,
    output                  empty,
    output     [ADDR_W:0]   fill_level
);

reg [DATA_W-1:0] mem [0:DEPTH-1];
reg [ADDR_W:0]   wr_ptr;
reg [ADDR_W:0]   rd_ptr;
integer idx;

wire do_write = wr_en && !full;
wire do_read  = rd_en && !empty;

assign fill_level = wr_ptr - rd_ptr;
assign empty      = (wr_ptr == rd_ptr);
assign full       = (wr_ptr[ADDR_W] != rd_ptr[ADDR_W]) &&
                    (wr_ptr[ADDR_W-1:0] == rd_ptr[ADDR_W-1:0]);

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        wr_ptr  <= {(ADDR_W+1){1'b0}};
        rd_ptr  <= {(ADDR_W+1){1'b0}};
        rd_data <= {DATA_W{1'b0}};
        for (idx = 0; idx < DEPTH; idx = idx + 1) begin
            mem[idx] <= {DATA_W{1'b0}};
        end
    end else begin
        if (do_write) begin
            mem[wr_ptr[ADDR_W-1:0]] <= wr_data;
            wr_ptr <= wr_ptr + 1'b1;
        end
        if (do_read) begin
            rd_data <= mem[rd_ptr[ADDR_W-1:0]];
            rd_ptr  <= rd_ptr + 1'b1;
        end
    end
end

endmodule

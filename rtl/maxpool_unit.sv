// maxpool_unit.sv — MaxPool comparador
//
// Compara el valor de entrada con el maximo actual.
// Si es mayor, actualiza el maximo.
// clear inicializa a -128 (minimo int8).
// Procesa 1 valor por ciclo.

module maxpool_unit (
    input  logic        clk,
    input  logic        rst_n,

    input  logic signed [7:0]  x_in,
    input  logic               valid_in,
    input  logic               clear,     // iniciar nueva ventana

    output logic signed [7:0]  max_out,
    output logic               valid_out
);

    logic signed [7:0] max_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            max_r     <= -8'sd128;
            valid_out <= 0;
        end else if (clear) begin
            max_r     <= -8'sd128;
            valid_out <= 0;
        end else if (valid_in) begin
            max_r     <= (x_in > max_r) ? x_in : max_r;
            valid_out <= 1;
        end else begin
            valid_out <= 0;
        end
    end

    assign max_out = max_r;

endmodule

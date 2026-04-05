// mac_unit.sv — Unidad MAC para DPU INT8
//
// Pipeline de 2 ciclos:
//   Etapa 1: product_r = a_in * b_in      (solo multiplicacion)
//   Etapa 2: acc_r = acc_r + product_r     (solo suma)
//
// No depende de inferencia DSP48. Funciona en cualquier FPGA.
// Si se sintetiza en Xilinx, Vivado puede mapear a DSP48
// automaticamente, pero no es requisito.

module mac_unit (
    input  logic        clk,
    input  logic        rst_n,

    input  logic signed [8:0]  a_in,
    input  logic signed [7:0]  b_in,
    input  logic signed [31:0] bias_in,

    input  logic        valid_in,
    input  logic        load_bias,
    input  logic        clear,

    output logic signed [31:0] acc_out,
    output logic               valid_out
);

    // ── Etapa 1: multiplicacion ──
    logic signed [16:0] product_r;
    logic               s1_valid;
    logic               s1_bias;
    logic               s1_clear;
    logic signed [31:0] s1_bias_val;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            product_r  <= 0;
            s1_valid   <= 0;
            s1_bias    <= 0;
            s1_clear   <= 0;
            s1_bias_val <= 0;
        end else begin
            product_r  <= a_in * b_in;
            s1_valid   <= valid_in;
            s1_bias    <= load_bias;
            s1_clear   <= clear;
            s1_bias_val <= bias_in;
        end
    end

    // ── Etapa 2: acumulacion ──
    logic signed [31:0] acc_r;
    logic               valid_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_r   <= 0;
            valid_r <= 0;
        end else if (s1_clear) begin
            acc_r   <= 0;
            valid_r <= 0;
        end else if (s1_bias) begin
            acc_r   <= s1_bias_val;
            valid_r <= 0;
        end else if (s1_valid) begin
            acc_r   <= acc_r + {{15{product_r[16]}}, product_r};
            valid_r <= 1;
        end else begin
            valid_r <= 0;
        end
    end

    assign acc_out  = acc_r;
    assign valid_out = valid_r;

endmodule

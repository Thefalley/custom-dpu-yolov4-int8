// mac_array.sv — Array de N_MAC unidades MAC en paralelo
//
// Pipeline de 2 ciclos (igual que mac_unit):
//   Etapa 1: product[i] = a_in * b[i]      (solo multiplicacion)
//   Etapa 2: acc[i] = acc[i] + product[i]   (solo suma)
//
// Control (clear, load_bias, valid_in) se pipelinea por las 2 etapas.
// El conv_engine tiene 4+ ciclos entre pulsos de valid_in,
// asi que la latencia de 2 ciclos cabe sin cambios en la FSM.

module mac_array #(
    parameter N_MAC = 32
)(
    input  logic        clk,
    input  logic        rst_n,

    input  logic signed [8:0]  a_in,
    input  logic [N_MAC*8-1:0] b_packed,
    input  logic [N_MAC*32-1:0] bias_packed,

    input  logic        valid_in,
    input  logic        load_bias,
    input  logic        clear,

    output logic [N_MAC*32-1:0] acc_packed,
    output logic                valid_out
);

    // ── Etapa 1: multiplicacion ──
    logic signed [16:0] product_r [0:N_MAC-1];
    logic               s1_valid;
    logic               s1_bias;
    logic               s1_clear;
    logic [N_MAC*32-1:0] s1_bias_packed;

    integer i;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (i = 0; i < N_MAC; i++)
                product_r[i] <= 0;
            s1_valid <= 0;
            s1_bias  <= 0;
            s1_clear <= 0;
            s1_bias_packed <= 0;
        end else begin
            for (i = 0; i < N_MAC; i++)
                product_r[i] <= a_in * $signed(b_packed[i*8 +: 8]);
            s1_valid <= valid_in;
            s1_bias  <= load_bias;
            s1_clear <= clear;
            s1_bias_packed <= bias_packed;
        end
    end

    // ── Etapa 2: acumulacion ──
    logic signed [31:0] acc [0:N_MAC-1];
    logic               valid_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (i = 0; i < N_MAC; i++)
                acc[i] <= 0;
            valid_r <= 0;
        end else if (s1_clear) begin
            for (i = 0; i < N_MAC; i++)
                acc[i] <= 0;
            valid_r <= 0;
        end else if (s1_bias) begin
            for (i = 0; i < N_MAC; i++)
                acc[i] <= $signed(s1_bias_packed[i*32 +: 32]);
            valid_r <= 0;
        end else if (s1_valid) begin
            for (i = 0; i < N_MAC; i++)
                acc[i] <= acc[i] + {{15{product_r[i][16]}}, product_r[i]};
            valid_r <= 1;
        end else begin
            valid_r <= 0;
        end
    end

    genvar g;
    generate
        for (g = 0; g < N_MAC; g++) begin : pack_out
            assign acc_packed[g*32 +: 32] = acc[g];
        end
    endgenerate

    assign valid_out = valid_r;

endmodule

// leaky_relu.sv — QLinearLeakyRelu INT8 (pipeline 6 ciclos)
//
// Si x >= x_zp: y = multiply_shift(x - x_zp, M0_pos, n_pos) + y_zp
// Si x <  x_zp: y = multiply_shift(x - x_zp, M0_neg, n_neg) + y_zp
//
// Pipeline de 4 etapas. Latencia: 4 ciclos.
// Las dos ramas (pos/neg) se calculan en paralelo en un solo
// multiplicador cada una (etapa 2), y se selecciona al final.
//
// Etapa 1: x_shifted = x - x_zp, guardar is_positive
// Etapa 2: mult_pos = x_shifted * M0_pos (registrar)
//          mult_neg = x_shifted * M0_neg (registrar, paralelo)
// Etapa 3: round + shift ambas ramas (registrar)
// Etapa 4: mux(pos/neg) + y_zp + clamp (registrar salida)

module leaky_relu (
    input  logic        clk,
    input  logic        rst_n,

    input  logic signed [7:0]  x_in,
    input  logic               valid_in,

    input  logic signed [7:0]  x_zp,
    input  logic signed [7:0]  y_zp,
    input  logic [31:0]        M0_pos,
    input  logic [5:0]         n_pos,
    input  logic [31:0]        M0_neg,
    input  logic [5:0]         n_neg,

    output logic signed [7:0]  y_out,
    output logic               valid_out
);

    // ── Etapa 1: restar zero point + detectar signo ──
    logic signed [31:0] s1_shifted;
    logic               s1_is_pos;
    logic [5:0]         s1_npos, s1_nneg;
    logic signed [7:0]  s1_yzp;
    logic               s1_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_shifted <= 0; s1_is_pos <= 0;
            s1_npos <= 0; s1_nneg <= 0; s1_yzp <= 0; s1_valid <= 0;
        end else begin
            s1_shifted <= $signed({{24{x_in[7]}}, x_in}) - $signed({{24{x_zp[7]}}, x_zp});
            s1_is_pos  <= (x_in >= x_zp);
            s1_npos    <= n_pos;
            s1_nneg    <= n_neg;
            s1_yzp     <= y_zp;
            s1_valid   <= valid_in;
        end
    end

    // ── Etapa 2: multiplicar ambas ramas en paralelo ──
    logic signed [63:0] s2_mult_pos, s2_mult_neg;
    logic               s2_is_pos;
    logic [5:0]         s2_npos, s2_nneg;
    logic signed [7:0]  s2_yzp;
    logic               s2_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_mult_pos <= 0; s2_mult_neg <= 0; s2_is_pos <= 0;
            s2_npos <= 0; s2_nneg <= 0; s2_yzp <= 0; s2_valid <= 0;
        end else begin
            s2_mult_pos <= $signed(s1_shifted) * $signed({1'b0, M0_pos});
            s2_mult_neg <= $signed(s1_shifted) * $signed({1'b0, M0_neg});
            s2_is_pos   <= s1_is_pos;
            s2_npos     <= s1_npos;
            s2_nneg     <= s1_nneg;
            s2_yzp      <= s1_yzp;
            s2_valid    <= s1_valid;
        end
    end

    // ── Etapa 3: redondeo (solo suma int64) ──
    logic signed [63:0] s3_round_pos, s3_round_neg;
    logic               s3_is_pos;
    logic [5:0]         s3_npos, s3_nneg;
    logic signed [7:0]  s3_yzp;
    logic               s3_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_round_pos <= 0; s3_round_neg <= 0; s3_is_pos <= 0;
            s3_npos <= 0; s3_nneg <= 0; s3_yzp <= 0; s3_valid <= 0;
        end else begin
            // Solo suma int64 (1 operacion por etapa)
            if (s2_npos > 0)
                s3_round_pos <= s2_mult_pos + (64'sd1 <<< (s2_npos - 1));
            else
                s3_round_pos <= s2_mult_pos;

            if (s2_nneg > 0)
                s3_round_neg <= s2_mult_neg + (64'sd1 <<< (s2_nneg - 1));
            else
                s3_round_neg <= s2_mult_neg;

            s3_npos   <= s2_npos;
            s3_nneg   <= s2_nneg;
            s3_is_pos <= s2_is_pos;
            s3_yzp    <= s2_yzp;
            s3_valid  <= s2_valid;
        end
    end

    // ── Etapa 4: shift variable (solo barrel shifter) ──
    logic signed [31:0] s4_val_pos, s4_val_neg;
    logic               s4_is_pos;
    logic signed [7:0]  s4_yzp;
    logic               s4_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s4_val_pos <= 0; s4_val_neg <= 0; s4_is_pos <= 0;
            s4_yzp <= 0; s4_valid <= 0;
        end else begin
            // Solo shift (1 operacion por etapa)
            s4_val_pos <= s3_round_pos >>> s3_npos;
            s4_val_neg <= s3_round_neg >>> s3_nneg;
            s4_is_pos  <= s3_is_pos;
            s4_yzp     <= s3_yzp;
            s4_valid   <= s3_valid;
        end
    end

    // ── Etapa 5: mux + y_zp ──
    logic signed [31:0] s5_with_zp;
    logic               s5_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s5_with_zp <= 0; s5_valid <= 0;
        end else begin
            // Mux + suma (operaciones pequeñas)
            if (s4_is_pos)
                s5_with_zp <= s4_val_pos + {{24{s4_yzp[7]}}, s4_yzp};
            else
                s5_with_zp <= s4_val_neg + {{24{s4_yzp[7]}}, s4_yzp};
            s5_valid <= s4_valid;
        end
    end

    // ── Etapa 6: saturar ──
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            y_out <= 0; valid_out <= 0;
        end else begin
            if (s5_with_zp > 127)
                y_out <= 8'sd127;
            else if (s5_with_zp < -128)
                y_out <= -8'sd128;
            else
                y_out <= s5_with_zp[7:0];
            valid_out <= s5_valid;
        end
    end

endmodule

// elem_add.sv — QLinearAdd INT8 (pipeline 6 ciclos)
//
// Suma dos int8 con escalas diferentes, un solo shift al final.
// Pipeline de 5 etapas. Latencia: 5 ciclos.
//
// Etapa 1: a_shifted = a - a_zp, b_shifted = b - b_zp
// Etapa 2: temp_a = a_shifted * M0_a, temp_b = b_shifted * M0_b (paralelo)
// Etapa 3: combined = temp_a + temp_b
// Etapa 4: rounded = combined + 2^(n-1), shifted = rounded >>> n
// Etapa 5: result = shifted + y_zp, clamp

module elem_add (
    input  logic        clk,
    input  logic        rst_n,

    input  logic signed [7:0]  a_in,
    input  logic signed [7:0]  b_in,
    input  logic               valid_in,

    input  logic signed [7:0]  a_zp, b_zp, y_zp,
    input  logic [31:0]        M0_a, M0_b,
    input  logic [5:0]         n_shift,

    output logic signed [7:0]  y_out,
    output logic               valid_out
);

    // ── Etapa 1: restar zero points ──
    logic signed [31:0] s1_a_sh, s1_b_sh;
    logic [5:0]         s1_n;
    logic signed [7:0]  s1_yzp;
    logic               s1_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_a_sh <= 0; s1_b_sh <= 0; s1_n <= 0; s1_yzp <= 0; s1_valid <= 0;
        end else begin
            s1_a_sh <= $signed({{24{a_in[7]}}, a_in}) - $signed({{24{a_zp[7]}}, a_zp});
            s1_b_sh <= $signed({{24{b_in[7]}}, b_in}) - $signed({{24{b_zp[7]}}, b_zp});
            s1_n    <= n_shift;
            s1_yzp  <= y_zp;
            s1_valid <= valid_in;
        end
    end

    // ── Etapa 2: multiplicar en paralelo ──
    logic signed [63:0] s2_ta, s2_tb;
    logic [5:0]         s2_n;
    logic signed [7:0]  s2_yzp;
    logic               s2_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_ta <= 0; s2_tb <= 0; s2_n <= 0; s2_yzp <= 0; s2_valid <= 0;
        end else begin
            s2_ta    <= $signed(s1_a_sh) * $signed({1'b0, M0_a});
            s2_tb    <= $signed(s1_b_sh) * $signed({1'b0, M0_b});
            s2_n     <= s1_n;
            s2_yzp   <= s1_yzp;
            s2_valid <= s1_valid;
        end
    end

    // ── Etapa 3: sumar ──
    logic signed [63:0] s3_combined;
    logic [5:0]         s3_n;
    logic signed [7:0]  s3_yzp;
    logic               s3_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_combined <= 0; s3_n <= 0; s3_yzp <= 0; s3_valid <= 0;
        end else begin
            // TODO: VERIFICAR TIMING EN VIVADO (suma int64)
            s3_combined <= s2_ta + s2_tb;
            s3_n        <= s2_n;
            s3_yzp      <= s2_yzp;
            s3_valid    <= s2_valid;
        end
    end

    // ── Etapa 4: redondeo (solo suma int64) ──
    logic signed [63:0] s4_rounded;
    logic [5:0]         s4_n;
    logic signed [7:0]  s4_yzp;
    logic               s4_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s4_rounded <= 0; s4_n <= 0; s4_yzp <= 0; s4_valid <= 0;
        end else begin
            if (s3_n > 0)
                s4_rounded <= s3_combined + (64'sd1 <<< (s3_n - 1));
            else
                s4_rounded <= s3_combined;
            s4_n     <= s3_n;
            s4_yzp   <= s3_yzp;
            s4_valid <= s3_valid;
        end
    end

    // ── Etapa 5: shift variable (solo barrel shifter) ──
    logic signed [31:0] s5_shifted;
    logic signed [7:0]  s5_yzp;
    logic               s5_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s5_shifted <= 0; s5_yzp <= 0; s5_valid <= 0;
        end else begin
            s5_shifted <= s4_rounded >>> s4_n;
            s5_yzp     <= s4_yzp;
            s5_valid   <= s4_valid;
        end
    end

    // ── Etapa 6: y_zp + clamp ──
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            y_out <= 0; valid_out <= 0;
        end else begin
            begin
                logic signed [31:0] with_zp;
                with_zp = s5_shifted + {{24{s5_yzp[7]}}, s5_yzp};
                if (with_zp > 127)
                    y_out <= 8'sd127;
                else if (with_zp < -128)
                    y_out <= -8'sd128;
                else
                    y_out <= with_zp[7:0];
            end
            valid_out <= s5_valid;
        end
    end

endmodule

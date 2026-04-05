// requantize.sv — Requantizacion INT32 -> INT8 (pipeline 4 ciclos)
//
// Convierte el acumulador int32 de la convolucion en int8.
// Pipeline de 4 etapas, 1 resultado por ciclo (throughput 1).
// Latencia: 4 ciclos desde valid_in hasta valid_out.
//
// Etapa 1: mult = acc * M0           (int32 x int32 = int64)
// Etapa 2: rounded = mult + 2^(n-1)  (suma int64 para redondeo)
// Etapa 3: shifted = rounded >>> n    (shift aritmetico)
// Etapa 4: result = shifted + y_zp, clamp a [-128, 127]

module requantize (
    input  logic        clk,
    input  logic        rst_n,

    input  logic signed [31:0] acc_in,
    input  logic        valid_in,

    input  logic [31:0] M0,
    input  logic [5:0]  n_shift,
    input  logic signed [7:0]  y_zp,

    output logic signed [7:0]  y_out,
    output logic               valid_out
);

    // ── Etapa 1: multiplicacion ──
    logic signed [63:0] s1_mult;
    logic [5:0]         s1_n;
    logic signed [7:0]  s1_yzp;
    logic               s1_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_mult  <= 0;
            s1_n     <= 0;
            s1_yzp   <= 0;
            s1_valid <= 0;
        end else begin
            s1_mult  <= $signed(acc_in) * $signed({1'b0, M0});
            s1_n     <= n_shift;
            s1_yzp   <= y_zp;
            s1_valid <= valid_in;
        end
    end

    // ── Etapa 2: redondeo (sumar 2^(n-1)) ──
    logic signed [63:0] s2_rounded;
    logic [5:0]         s2_n;
    logic signed [7:0]  s2_yzp;
    logic               s2_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_rounded <= 0;
            s2_n       <= 0;
            s2_yzp     <= 0;
            s2_valid   <= 0;
        end else begin
            // TODO: VERIFICAR TIMING EN VIVADO DE ESTE PATH (suma int64)
            if (s1_n > 0)
                s2_rounded <= s1_mult + (64'sd1 <<< (s1_n - 1));
            else
                s2_rounded <= s1_mult;
            s2_n     <= s1_n;
            s2_yzp   <= s1_yzp;
            s2_valid <= s1_valid;
        end
    end

    // ── Etapa 3: shift aritmetico ──
    logic signed [31:0] s3_shifted;
    logic signed [7:0]  s3_yzp;
    logic               s3_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_shifted <= 0;
            s3_yzp     <= 0;
            s3_valid   <= 0;
        end else begin
            // TODO: VERIFICAR TIMING EN VIVADO DE ESTE PATH (barrel shifter 64 bits)
            s3_shifted <= (s2_rounded >>> s2_n);
            s3_yzp     <= s2_yzp;
            s3_valid   <= s2_valid;
        end
    end

    // ── Etapa 4: sumar y_zp + saturar ──
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            y_out     <= 0;
            valid_out <= 0;
        end else begin
            // TODO: VERIFICAR TIMING EN VIVADO (suma 32 bits + comparacion)
            begin
                logic signed [31:0] with_zp;
                with_zp = s3_shifted + {{24{s3_yzp[7]}}, s3_yzp};
                if (with_zp > 127)
                    y_out <= 8'sd127;
                else if (with_zp < -128)
                    y_out <= -8'sd128;
                else
                    y_out <= with_zp[7:0];
            end
            valid_out <= s3_valid;
        end
    end

endmodule

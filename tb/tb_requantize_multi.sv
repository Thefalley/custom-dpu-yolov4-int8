// tb_requantize_multi.sv — Test requantize con 8 pixeles x 32 filtros = 256 valores
//
// Verifica que la requantizacion funciona para pixeles en distintas
// posiciones: esquinas (con padding), bordes, centro.
// Si los 256 valores coinciden, no es coincidencia.

`timescale 1ns / 1ps

module tb_requantize_multi;

    logic        clk, rst_n;
    logic signed [31:0] acc_in;
    logic        valid_in;
    logic [31:0] M0;
    logic [5:0]  n_shift;
    logic signed [7:0] y_zp;
    logic signed [7:0] y_out;
    logic        valid_out;

    requantize uut (.*);

    always #5 clk = ~clk;

    // 8 pixeles x 32 filtros = 256 acumuladores y 256 salidas esperadas
    localparam N_TOTAL = 256;
    logic signed [31:0] acc_golden [0:N_TOTAL-1];
    logic signed [7:0]  out_golden [0:N_TOTAL-1];

    initial begin
        $readmemh("tb/golden_mem/multi_pixel_acc.mem", acc_golden);
        $readmemh("tb/golden_mem/multi_pixel_out.mem", out_golden);
    end

    integer i, n_pass, n_fail;
    integer pixel_idx, filter_idx;

    initial begin
        clk = 0; rst_n = 0;
        acc_in = 0; valid_in = 0;
        M0      = 32'h2728529e;
        n_shift = 6'd37;
        y_zp    = -8'sd17;

        #20 rst_n = 1;
        #10;

        n_pass = 0;
        n_fail = 0;

        $display("");
        $display("=== Requantize multi-pixel: 8 pixeles x 32 filtros = 256 valores ===");

        // Pipeline de 4 ciclos: enviar dato, esperar valid_out
        for (i = 0; i < N_TOTAL; i = i + 1) begin
            @(posedge clk);
            acc_in = acc_golden[i];
            valid_in = 1;
            @(posedge clk);
            valid_in = 0;

            // Esperar valid_out (4 ciclos de pipeline)
            while (!valid_out) @(posedge clk);

            pixel_idx = i / 32;
            filter_idx = i % 32;

            if (y_out == out_golden[i]) begin
                n_pass = n_pass + 1;
            end else begin
                $display("  FAIL pixel=%0d filter=%0d: acc=%0d -> got %0d, expected %0d",
                         pixel_idx, filter_idx, acc_golden[i], y_out, out_golden[i]);
                n_fail = n_fail + 1;
            end
        end

        $display("");
        $display("  Resultado: %0d/%0d PASS, %0d FAIL", n_pass, N_TOTAL, n_fail);
        if (n_fail == 0)
            $display("  PASS — requantize verificado en 8 posiciones distintas");
        else
            $display("  FAIL");
        $display("");
        $finish;
    end

endmodule

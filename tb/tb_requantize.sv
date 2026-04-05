// tb_requantize.sv — Testbench para requantize
//
// Verifica multiply_shift con los 32 acumuladores del pixel (0,0)
// de layer_005. Cada acumulador debe producir el int8 correcto.

`timescale 1ns / 1ps

module tb_requantize;

    logic        clk, rst_n;
    logic signed [31:0] acc_in;
    logic        valid_in;
    logic [31:0] M0;
    logic [5:0]  n_shift;
    logic signed [7:0] y_zp;
    logic signed [7:0] y_out;
    logic        valid_out;

    requantize uut (
        .clk      (clk),
        .rst_n    (rst_n),
        .acc_in   (acc_in),
        .valid_in (valid_in),
        .M0       (M0),
        .n_shift  (n_shift),
        .y_zp     (y_zp),
        .y_out    (y_out),
        .valid_out(valid_out)
    );

    always #5 clk = ~clk;

    // Acumuladores de los 32 filtros para pixel (0,0) de layer_005
    // (leidos del golden: layer005_pixel00_acc.mem)
    logic signed [31:0] acc_golden [0:31];
    logic signed [7:0]  out_golden [0:31];

    initial begin
        // Valores reales del golden
        // acc[0] = 1367, out[0] = -10
        // acc[1] = 2968, out[1] = -3
        // etc. Cargados desde .mem
        $readmemh("tb/golden_mem/layer005_pixel00_acc.mem", acc_golden);
        $readmemh("tb/golden_mem/layer005_pixel00_out.mem", out_golden);
    end

    integer i;
    integer n_pass, n_fail;

    initial begin
        $dumpfile("tb_requantize.vcd");
        $dumpvars(0, tb_requantize);

        clk = 0; rst_n = 0;
        acc_in = 0; valid_in = 0;

        // Parametros de layer_005
        M0      = 32'h2728529e;  // 656954014
        n_shift = 6'd37;
        y_zp    = -8'sd17;

        #20 rst_n = 1;
        #10;

        n_pass = 0;
        n_fail = 0;

        $display("");
        $display("=== Requantize: 32 acumuladores de pixel (0,0) ===");
        $display("  M0 = %0d (0x%08h)", M0, M0);
        $display("  n_shift = %0d", n_shift);
        $display("  y_zp = %0d", y_zp);
        $display("");

        for (i = 0; i < 32; i = i + 1) begin
            @(posedge clk);
            acc_in = acc_golden[i];
            valid_in = 1;

            @(posedge clk);
            valid_in = 0;

            // Esperar resultado (1 ciclo de latencia)
            @(posedge clk);

            if (y_out == out_golden[i]) begin
                n_pass = n_pass + 1;
            end else begin
                $display("  [%2d] FAIL: acc=%0d -> got %0d, expected %0d",
                         i, acc_golden[i], y_out, out_golden[i]);
                n_fail = n_fail + 1;
            end
        end

        $display("");
        $display("  Resultado: %0d/32 PASS, %0d FAIL", n_pass, n_fail);
        if (n_fail == 0)
            $display("  PASS");
        else
            $display("  FAIL");

        $display("");
        $finish;
    end

endmodule

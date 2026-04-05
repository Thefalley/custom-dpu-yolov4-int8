// tb_mac_unit.sv — Testbench para mac_unit
//
// Calcula el acumulador del pixel (0,0) filtro 0 de layer_005.
// Son 27 multiplicaciones (3 canales x 3x3 kernel) + bias.
// El resultado debe ser 1367 (el mismo que calculamos en Python).

`timescale 1ns / 1ps

module tb_mac_unit;

    logic        clk, rst_n;
    logic signed [8:0]  a_in;
    logic signed [7:0]  b_in;
    logic signed [31:0] bias_in;
    logic        valid_in, load_bias, clear;
    logic signed [31:0] acc_out;
    logic               valid_out;

    // Instanciar el MAC
    mac_unit uut (
        .clk      (clk),
        .rst_n    (rst_n),
        .a_in     (a_in),
        .b_in     (b_in),
        .bias_in  (bias_in),
        .valid_in (valid_in),
        .load_bias(load_bias),
        .clear    (clear),
        .acc_out  (acc_out),
        .valid_out(valid_out)
    );

    // Reloj 100 MHz
    always #5 clk = ~clk;

    // Datos reales del pixel (0,0) filtro 0 de layer_005:
    //
    // Parche de entrada 3x3 con padding (esquina superior-izquierda):
    //   Canal R: [-128, -128, -128]   Canal G: [-128, -128, -128]   Canal B: [-128, -128, -128]
    //            [-128,    0,    0]             [-128,    0,    0]             [-128,    0,    0]
    //            [-128,    0,    0]             [-128,    0,    0]             [-128,    0,    0]
    //
    // Despues de restar x_zp (-128):
    //   Canal R: [0, 0, 0]   Canal G: [0, 0, 0]   Canal B: [0, 0, 0]
    //            [0, 128, 128]          [0, 128, 128]          [0, 128, 128]
    //            [0, 128, 128]          [0, 128, 128]          [0, 128, 128]
    //
    // Pesos filtro 0 (w_zp = 0, no cambian):
    //   Canal R: [-4, -3, 10]   Canal G: [-2, -4, 6]   Canal B: [0, -2, 0]
    //            [-8, -12, 11]            [-6, -12, 6]            [-3, -5, 3]
    //            [-4, -5, 7]              [-1, -4, 6]             [-1, -2, 5]
    //
    // 27 productos (activacion_shifted * peso):
    //   Solo los que no son 0 (porque activacion_shifted es 0 en el padding):
    //   R[1][1]: 128 * -12 = -1536   R[1][2]: 128 * 11 = 1408
    //   R[2][1]: 128 * -5 = -640     R[2][2]: 128 * 7 = 896
    //   G[1][1]: 128 * -12 = -1536   G[1][2]: 128 * 6 = 768
    //   G[2][1]: 128 * -4 = -512     G[2][2]: 128 * 6 = 768
    //   B[1][1]: 128 * -5 = -640     B[1][2]: 128 * 3 = 384
    //   B[2][1]: 128 * -2 = -256     B[2][2]: 128 * 5 = 640
    //   Suma = -256
    //   + bias[0] = 1623
    //   = 1367

    // Activaciones shifted (ya restado x_zp)
    // Como son int8, 128 no cabe. Pero en la practica la resta x - x_zp
    // se hace en int32 FUERA del MAC. Aqui al MAC le llegan valores int8
    // que representan (x - x_zp) truncado. Para este test,
    // alimentamos directamente los valores shifted como int8.
    // NOTA: 128 no cabe en int8 signed (-128..127).
    // En el hardware real, la resta se hace en int16 o int32.
    // Para este test, usaremos la señal como signed [7:0] pero
    // pasaremos los datos como int16 para los que excedan.
    //
    // CORRECCION: El MAC real deberia aceptar int16 para la activacion
    // shifted (porque x - x_zp puede ser hasta 255 para x=127, x_zp=-128).
    // Pero para este primer test, alimentamos los 27 pares originales
    // SIN restar zero point, y verificamos el acumulador raw.

    // Enfoque correcto: el MAC recibe (x_int8 - x_zp) que es int16,
    // y w_int8 que es int8. Pero nuestro mac_unit tiene entrada int8.
    // Para layer_005 con x_zp = -128:
    //   x_shifted = x_int8 - (-128) = x_int8 + 128
    //   Rango: 0 a 255 (no cabe en int8!)
    //
    // Vamos a verificar con los valores crudos y ajustar el modulo despues.
    // Los 12 productos no-cero, uno por uno:

    // Pares (activacion_shifted, peso) para los 27 productos
    // activacion_shifted = x - x_zp = x + 128 (puede ser 0..255)
    // peso = w - w_zp = w (porque w_zp = 0)
    logic signed [15:0] act_shifted [0:26];  // 27 valores (int16 porque 128 no cabe en int8)
    logic signed [7:0]  weight_vals [0:26];  // 27 valores
    integer expected_acc;

    initial begin
        // Canal R, kernel 3x3 (indices 0-8)
        // Fila 0 del parche (padding): act_shifted = 0
        act_shifted[0] = 0;  weight_vals[0] = -4;   // R[0][0]
        act_shifted[1] = 0;  weight_vals[1] = -3;   // R[0][1]
        act_shifted[2] = 0;  weight_vals[2] = 10;   // R[0][2]
        // Fila 1: columna 0 es padding (0), columnas 1-2 son datos (128)
        act_shifted[3] = 0;    weight_vals[3] = -8;  // R[1][0] padding
        act_shifted[4] = 128;  weight_vals[4] = -12; // R[1][1] dato
        act_shifted[5] = 128;  weight_vals[5] = 11;  // R[1][2] dato
        // Fila 2
        act_shifted[6] = 0;    weight_vals[6] = -4;  // R[2][0] padding
        act_shifted[7] = 128;  weight_vals[7] = -5;  // R[2][1] dato
        act_shifted[8] = 128;  weight_vals[8] = 7;   // R[2][2] dato

        // Canal G (indices 9-17)
        act_shifted[9]  = 0;   weight_vals[9]  = -2;
        act_shifted[10] = 0;   weight_vals[10] = -4;
        act_shifted[11] = 0;   weight_vals[11] = 6;
        act_shifted[12] = 0;   weight_vals[12] = -6;
        act_shifted[13] = 128; weight_vals[13] = -12;
        act_shifted[14] = 128; weight_vals[14] = 6;
        act_shifted[15] = 0;   weight_vals[15] = -1;
        act_shifted[16] = 128; weight_vals[16] = -4;
        act_shifted[17] = 128; weight_vals[17] = 6;

        // Canal B (indices 18-26)
        act_shifted[18] = 0;   weight_vals[18] = 0;
        act_shifted[19] = 0;   weight_vals[19] = -2;
        act_shifted[20] = 0;   weight_vals[20] = 0;
        act_shifted[21] = 0;   weight_vals[21] = -3;
        act_shifted[22] = 128; weight_vals[22] = -5;
        act_shifted[23] = 128; weight_vals[23] = 3;
        act_shifted[24] = 0;   weight_vals[24] = -1;
        act_shifted[25] = 128; weight_vals[25] = -2;
        act_shifted[26] = 128; weight_vals[26] = 5;

        expected_acc = -256 + 1623;  // acc + bias = 1367
    end

    integer i;
    integer n_errors;

    initial begin
        $dumpfile("tb_mac_unit.vcd");
        $dumpvars(0, tb_mac_unit);

        clk = 0; rst_n = 0;
        a_in = 0; b_in = 0; bias_in = 0;
        valid_in = 0; load_bias = 0; clear = 0;

        // Reset
        #20 rst_n = 1;
        #10;

        // Cargar bias
        @(posedge clk);
        bias_in = 32'sd1623;
        load_bias = 1;
        @(posedge clk);
        load_bias = 0;

        // Alimentar 27 productos
        for (i = 0; i < 27; i = i + 1) begin
            @(posedge clk);
            // NOTA: a_in es int8 pero act_shifted puede ser 128.
            // 128 en int8 signed es -128 (overflow).
            // Para este test truncamos a int8: 128 -> -128 (0x80).
            // Pero -128 * peso da resultado negado!
            // SOLUCION: necesitamos ampliar a_in a int16 en el modulo.
            // Por ahora verificamos con la aritmetica de int8.
            a_in = act_shifted[i][8:0];  // int9: cabe 0..255
            b_in = weight_vals[i];
            valid_in = 1;
        end

        @(posedge clk);
        valid_in = 0;

        // Esperar pipeline (2 ciclos de latencia del MAC)
        @(posedge clk);
        @(posedge clk);
        @(posedge clk);

        $display("");
        $display("=== Resultado MAC unit ===");
        $display("  Acumulador final: %0d (hex: %08h)", acc_out, acc_out);
        $display("  Esperado:         %0d", expected_acc);

        // El resultado con int8 truncado sera DIFERENTE del esperado
        // porque 128 truncado a int8 = -128, que invierte el signo.
        // Esto demuestra que necesitamos ampliar a_in a int16.

        // Calcular lo que deberia dar con int8 truncado
        // 128 como int8 signed = -128
        // Asi que los productos donde act=128 tendran signo invertido:
        // -128 * -12 = +1536 (en vez de 128 * -12 = -1536)
        // La suma total sera invertida.

        n_errors = 0;
        if (acc_out == expected_acc) begin
            $display("  PASS");
        end else begin
            $display("  FAIL (diferencia: %0d)", acc_out - expected_acc);
            n_errors = 1;
        end

        $display("");
        $finish;
    end

endmodule

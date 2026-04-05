// tb_conv_row0.sv — Procesar TODA la fila 0 de layer_005
//
// 416 pixeles x 32 filtros = 13,312 salidas int8
// Verifica contra golden fila completa.
// Esto demuestra que el hardware puede procesar una fila entera correctamente.

`timescale 1ns / 1ps

module tb_conv_row0;

    localparam N_MAC   = 32;
    localparam C_IN    = 3;
    localparam C_OUT   = 32;
    localparam W_IN    = 416;
    localparam W_PAD   = 418;  // 416 + 2 padding
    localparam KH      = 3;
    localparam KW      = 3;

    logic clk, rst_n;

    // MAC array
    logic signed [8:0]    a_in;
    logic [N_MAC*8-1:0]   b_packed;
    logic [N_MAC*32-1:0]  bias_packed;
    logic valid_in, load_bias, clear_mac;
    logic [N_MAC*32-1:0]  acc_packed;
    logic mac_vo;

    mac_array #(.N_MAC(N_MAC)) u_mac (
        .clk(clk), .rst_n(rst_n),
        .a_in(a_in), .b_packed(b_packed), .bias_packed(bias_packed),
        .valid_in(valid_in), .load_bias(load_bias), .clear(clear_mac),
        .acc_packed(acc_packed), .valid_out(mac_vo)
    );

    // Requantizer
    logic signed [31:0] rq_acc;
    logic rq_vi;
    logic signed [7:0] rq_out;
    logic rq_vo;

    requantize u_rq (
        .clk(clk), .rst_n(rst_n),
        .acc_in(rq_acc), .valid_in(rq_vi),
        .M0(32'h2728529e), .n_shift(6'd37), .y_zp(-8'sd17),
        .y_out(rq_out), .valid_out(rq_vo)
    );

    always #5 clk = ~clk;

    // Datos
    logic signed [7:0] weights [0:863];     // [32, 3, 3, 3]
    logic signed [31:0] bias_vals [0:31];   // [32]
    logic signed [7:0] golden_row [0:13311]; // [32, 416] = primera fila salida

    // Filas de entrada shifted: [kh][ic] cada una de W_PAD valores
    logic signed [8:0] input_rows [0:9*W_PAD-1];  // 9 filas x 418

    initial begin
        $readmemh("tb/golden_mem/layer005_weights.mem", weights);
        $readmemh("tb/golden_mem/layer005_bias.mem", bias_vals);
        $readmemh("tb/golden_mem/layer005_row0_golden.mem", golden_row);

        // Cargar las 9 filas de input (kh=0..2, ic=0..2)
        $readmemh("tb/golden_mem/layer005_row0_input_kh0_ic0.mem", input_rows, 0*W_PAD, 1*W_PAD-1);
        $readmemh("tb/golden_mem/layer005_row0_input_kh0_ic1.mem", input_rows, 1*W_PAD, 2*W_PAD-1);
        $readmemh("tb/golden_mem/layer005_row0_input_kh0_ic2.mem", input_rows, 2*W_PAD, 3*W_PAD-1);
        $readmemh("tb/golden_mem/layer005_row0_input_kh1_ic0.mem", input_rows, 3*W_PAD, 4*W_PAD-1);
        $readmemh("tb/golden_mem/layer005_row0_input_kh1_ic1.mem", input_rows, 4*W_PAD, 5*W_PAD-1);
        $readmemh("tb/golden_mem/layer005_row0_input_kh1_ic2.mem", input_rows, 5*W_PAD, 6*W_PAD-1);
        $readmemh("tb/golden_mem/layer005_row0_input_kh2_ic0.mem", input_rows, 6*W_PAD, 7*W_PAD-1);
        $readmemh("tb/golden_mem/layer005_row0_input_kh2_ic1.mem", input_rows, 7*W_PAD, 8*W_PAD-1);
        $readmemh("tb/golden_mem/layer005_row0_input_kh2_ic2.mem", input_rows, 8*W_PAD, 9*W_PAD-1);
    end

    integer ow, kh, kw, ic, m, w_idx, row_idx;
    integer n_pass, n_fail, n_total;
    logic signed [31:0] acc_m;
    logic signed [7:0] expected;

    initial begin
        clk=0; rst_n=0;
        a_in=0; b_packed=0; bias_packed=0;
        valid_in=0; load_bias=0; clear_mac=0;
        rq_acc=0; rq_vi=0;

        #20 rst_n=1;
        @(posedge clk); @(posedge clk);

        n_pass=0; n_fail=0; n_total=0;

        $display("");
        $display("=== Conv Row 0: 416 pixeles x 32 filtros = 13312 valores ===");

        // Preparar bias empaquetado (mismo para todos los pixeles)
        for (m=0; m<N_MAC; m++)
            bias_packed[m*32 +: 32] = bias_vals[m];

        // Procesar cada pixel de la fila
        for (ow = 0; ow < W_IN; ow++) begin
            // Clear acumuladores
            clear_mac=1; @(posedge clk); clear_mac=0; @(posedge clk);

            // Cargar bias
            load_bias=1; @(posedge clk); load_bias=0; @(posedge clk);

            // 27 pasos MAC: kh, kw, ic
            for (kh=0; kh<KH; kh++) begin
                for (kw=0; kw<KW; kw++) begin
                    for (ic=0; ic<C_IN; ic++) begin
                        // Activacion: input_rows[kh*3+ic] fila, columna ow+kw (en padded)
                        row_idx = (kh*C_IN + ic) * W_PAD + ow + kw;
                        a_in = input_rows[row_idx];

                        // Pesos de cada filtro
                        for (m=0; m<N_MAC; m++) begin
                            w_idx = m*27 + ic*9 + kh*3 + kw;
                            b_packed[m*8 +: 8] = weights[w_idx];
                        end

                        valid_in=1; @(posedge clk); valid_in=0; @(posedge clk);
                    end
                end
            end

            @(posedge clk);

            // Requantizar y verificar los 32 canales
            for (m=0; m<N_MAC; m++) begin
                acc_m = $signed(acc_packed[m*32 +: 32]);
                rq_acc = acc_m; rq_vi=1;
                @(posedge clk); rq_vi=0; @(posedge clk);

                // Golden: layout [C_OUT, W_IN] = [32, 416]
                // golden_row[oc * W_IN + ow]
                expected = golden_row[m * W_IN + ow];

                if (rq_out == expected)
                    n_pass++;
                else begin
                    if (n_fail < 10)
                        $display("  FAIL ow=%0d f%0d: got %0d exp %0d (acc=%0d)",
                                 ow, m, rq_out, expected, acc_m);
                    n_fail++;
                end
                n_total++;
            end

            // Progreso cada 100 pixeles
            if (ow % 100 == 99)
                $display("  pixel %0d/416 procesado... (%0d pass, %0d fail)", ow+1, n_pass, n_fail);
        end

        $display("");
        $display("  TOTAL: %0d/%0d PASS, %0d FAIL", n_pass, n_total, n_fail);
        if (n_fail == 0)
            $display("  PASS — fila completa bit-exact con golden");
        else
            $display("  FAIL — %0d errores", n_fail);
        $display("");
        $finish;
    end

endmodule

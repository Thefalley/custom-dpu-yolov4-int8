// tb_conv_engine_4rows.sv — Conv engine con primeras 4 filas de layer_005
// 416 pixels × 4 filas × 32 filtros = 53,248 valores
// Imagen real, no datos de test.

`timescale 1ns / 1ps

module tb_conv_engine_4rows;

    localparam N_MAC = 32;
    localparam H_IN = 416;
    localparam W_IN = 416;
    localparam C_IN = 3;
    localparam N_INPUT = C_IN * H_IN * W_IN;  // 519168

    logic clk, rst_n;
    always #5 clk = ~clk;

    // DDR
    logic [24:0] ce_rda, ce_wra;
    logic [7:0] ce_wrd, ddr_rdd;
    logic ce_rde, ce_wre;
    logic [24:0] tb_wa;
    logic [7:0] tb_wd;
    logic tb_we;
    logic ea;
    logic [24:0] dwa; logic [7:0] dwd; logic dwe;
    assign dwa = ea ? ce_wra : tb_wa;
    assign dwd = ea ? ce_wrd : tb_wd;
    assign dwe = ea ? ce_wre : tb_we;
    logic [31:0] dbr, dbw;

    ddr_model #(.DDR_SIZE(8*1024*1024)) u_ddr (
        .clk(clk), .rst_n(rst_n),
        .wr_addr(dwa), .wr_data(dwd), .wr_en(dwe),
        .rd_addr(ce_rda), .rd_data(ddr_rdd), .rd_en(ce_rde),
        .total_bytes_read(dbr), .total_bytes_written(dbw)
    );

    logic start_ce, done_ce, busy_ce;
    // Solo procesar 4 filas: cfg_h_in=6 (4 filas salida + 2 para kernel 3x3)
    // NO — necesitamos la imagen completa pero solo verificamos 4 filas de salida
    // El conv_engine procesa TODA la imagen (h_out=416 filas)
    // Para velocidad: usar h_in=6 (produce h_out=6 con pad=1)
    // Mejor: usar las 4 primeras filas = h_in=4, h_out=4

    conv_engine #(.N_MAC(N_MAC)) u_ce (
        .clk(clk), .rst_n(rst_n),
        .cfg_c_in(10'd3), .cfg_c_out(10'd32),
        .cfg_h_in(10'd416), .cfg_w_in(10'd416),
        .cfg_ksize(2'd2), .cfg_stride(1'd0), .cfg_pad(1'd1),
        .cfg_x_zp(-9'sd128), .cfg_w_zp(8'sd0),
        .cfg_M0(32'h2728529e), .cfg_n_shift(6'd37), .cfg_y_zp(-8'sd17),
        .cfg_addr_input(25'h000000),
        .cfg_addr_weights(25'h100000),
        .cfg_addr_bias(25'h110000),
        .cfg_addr_output(25'h200000),
        .start(start_ce), .done(done_ce), .busy(busy_ce),
        .ddr_rd_addr(ce_rda), .ddr_rd_data(ddr_rdd), .ddr_rd_en(ce_rde),
        .ddr_wr_addr(ce_wra), .ddr_wr_data(ce_wrd), .ddr_wr_en(ce_wre)
    );

    // Datos
    logic signed [7:0] input_act [0:N_INPUT-1];
    logic signed [7:0] weights [0:863];
    logic signed [31:0] bias_vals [0:31];
    logic signed [7:0] golden [0:53247]; // 32ch × 4rows × 416cols

    initial begin
        $readmemh("tb/golden_mem/layer005_input.mem", input_act);
        $readmemh("tb/golden_mem/layer005_weights.mem", weights);
        $readmemh("tb/golden_mem/layer005_bias.mem", bias_vals);
        $readmemh("tb/golden_mem/layer005_output_4rows.mem", golden);
    end

    integer i, m, oh, ow;
    integer n_pass, n_fail;
    logic signed [7:0] expected;
    logic [7:0] result_byte;

    initial begin
        clk = 0; rst_n = 0; start_ce = 0; ea = 0;
        tb_wa = 0; tb_wd = 0; tb_we = 0;

        #20 rst_n = 1;
        @(posedge clk); @(posedge clk);

        // Cargar input en DDR
        $display("Cargando input (%0d bytes)...", N_INPUT);
        for (i = 0; i < N_INPUT; i++) begin
            @(posedge clk);
            tb_wa = i;
            tb_wd = input_act[i];
            tb_we = 1;
        end
        @(posedge clk); tb_we = 0;

        // Cargar pesos
        for (i = 0; i < 864; i++) begin
            @(posedge clk);
            tb_wa = 25'h100000 + i;
            tb_wd = weights[i];
            tb_we = 1;
        end
        @(posedge clk); tb_we = 0;

        // Cargar bias
        for (m = 0; m < 32; m++) begin
            for (int b = 0; b < 4; b++) begin
                @(posedge clk);
                tb_wa = 25'h110000 + m*4 + b;
                tb_wd = (bias_vals[m] >> (b*8)) & 8'hFF;
                tb_we = 1;
            end
        end
        @(posedge clk); tb_we = 0;

        $display("Datos cargados. Ejecutando conv_engine...");

        // START
        ea = 1;
        @(posedge clk); start_ce = 1;
        @(posedge clk); start_ce = 0;

        // Esperar done (con timeout largo)
        while (!done_ce) @(posedge clk);

        $display("DONE. DDR leidos: %0d, escritos: %0d", dbr, dbw);

        // Verificar primeras 4 filas
        n_pass = 0; n_fail = 0;
        for (oh = 0; oh < 4; oh++) begin
            for (m = 0; m < 32; m++) begin
                for (ow = 0; ow < 416; ow++) begin
                    result_byte = u_ddr.mem[25'h200000 + m*416*416 + oh*416 + ow];
                    expected = golden[m * 4 * 416 + oh * 416 + ow];
                    if ($signed(result_byte) == expected)
                        n_pass++;
                    else begin
                        if (n_fail < 5)
                            $display("  FAIL oh=%0d ch=%0d ow=%0d: got %0d exp %0d",
                                     oh, m, ow, $signed(result_byte), expected);
                        n_fail++;
                    end
                end
            end
            $display("  Fila %0d: %0d pass, %0d fail", oh, n_pass, n_fail);
        end

        $display("");
        $display("Resultado: %0d/%0d %s", n_pass, 4*32*416,
                 (n_fail == 0) ? "PASS" : "FAIL");
        $finish;
    end

endmodule

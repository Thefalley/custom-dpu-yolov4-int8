// tb_conv_engine.sv — Test del conv_engine autonomo
//
// El testbench solo:
//   1. Carga datos en DDR (como haria el ARM)
//   2. Configura parametros
//   3. Pulsa start
//   4. Espera done
//   5. Lee resultado de DDR y compara con golden
//
// El conv_engine hace TODO internamente (leer DDR, MAC, requant, escribir DDR)

`timescale 1ns / 1ps

module tb_conv_engine;

    localparam N_MAC = 32;
    localparam ROWS_TEST = 2;  // solo 2 filas para test rapido

    logic clk, rst_n;
    always #5 clk = ~clk;

    // DDR
    logic [24:0] ce_rd_addr, ce_wr_addr;
    logic [7:0]  ce_wr_data;
    logic        ce_rd_en, ce_wr_en;
    logic [7:0]  ddr_rd_data;
    logic [31:0] ddr_bytes_r, ddr_bytes_w;

    // DDR tambien necesita puerto para que el testbench cargue datos
    logic [24:0] tb_wr_addr;
    logic [7:0]  tb_wr_data;
    logic        tb_wr_en;

    // Mux: testbench o conv_engine escriben en DDR
    logic [24:0] ddr_wr_addr_mux;
    logic [7:0]  ddr_wr_data_mux;
    logic        ddr_wr_en_mux;

    logic engine_active;

    assign ddr_wr_addr_mux = engine_active ? ce_wr_addr : tb_wr_addr;
    assign ddr_wr_data_mux = engine_active ? ce_wr_data : tb_wr_data;
    assign ddr_wr_en_mux   = engine_active ? ce_wr_en   : tb_wr_en;

    ddr_model #(.DDR_SIZE(8*1024*1024)) u_ddr (
        .clk(clk), .rst_n(rst_n),
        .wr_addr(ddr_wr_addr_mux), .wr_data(ddr_wr_data_mux), .wr_en(ddr_wr_en_mux),
        .rd_addr(ce_rd_addr), .rd_data(ddr_rd_data), .rd_en(ce_rd_en),
        .total_bytes_read(ddr_bytes_r), .total_bytes_written(ddr_bytes_w)
    );

    // Conv engine
    logic start_ce, done_ce, busy_ce;

    conv_engine #(.N_MAC(N_MAC)) u_ce (
        .clk(clk), .rst_n(rst_n),
        .cfg_c_in(10'd3), .cfg_c_out(10'd32),
        .cfg_h_in(10'd416), .cfg_w_in(10'd416),
        .cfg_ksize(2'd2),    // 3x3
        .cfg_stride(1'd0),   // stride 1
        .cfg_pad(1'd1),      // pad 1
        .cfg_x_zp(-9'sd128),
        .cfg_w_zp(8'sd0),
        .cfg_M0(32'h2728529e),
        .cfg_n_shift(6'd37),
        .cfg_y_zp(-8'sd17),
        .cfg_addr_input(25'h000000),
        .cfg_addr_weights(25'h100000),
        .cfg_addr_bias(25'h110000),
        .cfg_addr_output(25'h200000),
        .start(start_ce), .done(done_ce), .busy(busy_ce),
        .ddr_rd_addr(ce_rd_addr), .ddr_rd_data(ddr_rd_data), .ddr_rd_en(ce_rd_en),
        .ddr_wr_addr(ce_wr_addr), .ddr_wr_data(ce_wr_data), .ddr_wr_en(ce_wr_en)
    );

    // Golden y datos de entrada
    logic signed [7:0] input_act [0:519167];   // [1,3,416,416]
    logic signed [7:0] weights [0:863];        // [32,3,3,3]
    logic signed [31:0] bias_vals [0:31];      // [32]
    logic signed [7:0] golden [0:53247];       // [32, ROWS_TEST, 416]

    initial begin
        $readmemh("tb/golden_mem/layer005_input.mem", input_act);
        $readmemh("tb/golden_mem/layer005_weights.mem", weights);
        $readmemh("tb/golden_mem/layer005_bias.mem", bias_vals);
        $readmemh("tb/golden_mem/layer005_output_4rows.mem", golden);
    end

    integer i, m, oh, ow;
    integer n_pass, n_fail;
    logic [7:0] result_byte;
    logic signed [7:0] expected;

    initial begin
        clk=0; rst_n=0;
        start_ce=0; engine_active=0;
        tb_wr_addr=0; tb_wr_data=0; tb_wr_en=0;

        #20 rst_n=1;
        @(posedge clk); @(posedge clk);

        // ── ARM carga input en DDR @ 0x000000 ──
        $display("");
        $display("=== ARM carga datos en DDR ===");

        for (i = 0; i < 519168; i++) begin
            @(posedge clk);
            tb_wr_addr = i;
            tb_wr_data = input_act[i];
            tb_wr_en = 1;
        end
        @(posedge clk); tb_wr_en = 0;
        $display("  Input: 519168 bytes @ 0x000000");

        // ── ARM carga pesos en DDR @ 0x100000 ──
        for (i = 0; i < 864; i++) begin
            @(posedge clk);
            tb_wr_addr = 25'h100000 + i;
            tb_wr_data = weights[i];
            tb_wr_en = 1;
        end
        @(posedge clk); tb_wr_en = 0;
        $display("  Pesos: 864 bytes @ 0x100000");

        // ── ARM carga bias en DDR @ 0x110000 ──
        for (m = 0; m < 32; m++) begin
            for (int b = 0; b < 4; b++) begin
                @(posedge clk);
                tb_wr_addr = 25'h110000 + m*4 + b;
                tb_wr_data = (bias_vals[m] >> (b*8)) & 8'hFF;
                tb_wr_en = 1;
            end
        end
        @(posedge clk); tb_wr_en = 0;
        $display("  Bias: 128 bytes @ 0x110000");

        // ── ARM pulsa START ──
        $display("");
        $display("=== ARM pulsa START — conv_engine trabaja solo ===");

        engine_active = 1;
        @(posedge clk);
        start_ce = 1;
        @(posedge clk);
        start_ce = 0;

        // ── Esperar DONE ──
        $display("  Esperando done...");
        while (!done_ce) begin
            @(posedge clk);
        end
        engine_active = 0;

        $display("  DONE recibido");
        $display("  DDR bytes leidos:  %0d", ddr_bytes_r);
        $display("  DDR bytes escritos: %0d", ddr_bytes_w);

        // ── Verificar resultado en DDR ──
        $display("");
        $display("=== Verificando resultado en DDR ===");

        n_pass = 0;
        n_fail = 0;

        // Leer resultados directamente de la memoria del DDR model
        for (oh = 0; oh < ROWS_TEST; oh++) begin
            for (m = 0; m < 32; m++) begin
                for (ow = 0; ow < 416; ow++) begin
                    // Leer directamente del array interno del DDR model
                    result_byte = u_ddr.mem[25'h200000 + m * 416 * 416 + oh * 416 + ow];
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
            $display("  Fila %0d verificada: %0d pass, %0d fail", oh, n_pass, n_fail);
        end

        $display("");
        $display("  TOTAL: %0d/%0d %s",
                 n_pass, ROWS_TEST * 32 * 416,
                 (n_fail == 0) ? "PASS" : "FAIL");
        $display("");
        $finish;
    end

endmodule

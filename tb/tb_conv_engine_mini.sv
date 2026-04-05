// tb_conv_engine_mini.sv — Test rapido del conv_engine con imagen 8x8
// Solo 192 bytes de input, 864 pesos, 2048 salidas. Debuggea la FSM rapido.

`timescale 1ns / 1ps

module tb_conv_engine_mini;

    localparam N_MAC = 32;
    localparam H_IN = 8;
    localparam W_IN = 8;
    localparam N_INPUT = 192;   // 3*8*8
    localparam N_OUTPUT = 2048; // 32*8*8

    logic clk, rst_n;
    always #5 clk = ~clk;

    // DDR
    logic [24:0] ce_rd_addr, ce_wr_addr;
    logic [7:0]  ce_wr_data, ddr_rd_data;
    logic        ce_rd_en, ce_wr_en;

    logic [24:0] tb_wr_addr;
    logic [7:0]  tb_wr_data;
    logic        tb_wr_en;
    logic        engine_active;

    logic [24:0] ddr_wa;
    logic [7:0]  ddr_wd;
    logic        ddr_we;
    assign ddr_wa = engine_active ? ce_wr_addr : tb_wr_addr;
    assign ddr_wd = engine_active ? ce_wr_data : tb_wr_data;
    assign ddr_we = engine_active ? ce_wr_en   : tb_wr_en;

    logic [31:0] ddr_br, ddr_bw;

    ddr_model #(.DDR_SIZE(1*1024*1024)) u_ddr (
        .clk(clk), .rst_n(rst_n),
        .wr_addr(ddr_wa), .wr_data(ddr_wd), .wr_en(ddr_we),
        .rd_addr(ce_rd_addr), .rd_data(ddr_rd_data), .rd_en(ce_rd_en),
        .total_bytes_read(ddr_br), .total_bytes_written(ddr_bw)
    );

    logic start_ce, done_ce, busy_ce;

    conv_engine #(.N_MAC(N_MAC)) u_ce (
        .clk(clk), .rst_n(rst_n),
        .cfg_c_in(10'd3), .cfg_c_out(10'd32),
        .cfg_h_in(10'd8), .cfg_w_in(10'd8),
        .cfg_ksize(2'd2), .cfg_stride(1'd0), .cfg_pad(1'd1),
        .cfg_x_zp(-9'sd128), .cfg_w_zp(8'sd0),
        .cfg_M0(32'h2728529e), .cfg_n_shift(6'd37), .cfg_y_zp(-8'sd17),
        .cfg_addr_input(25'h000000),
        .cfg_addr_weights(25'h010000),
        .cfg_addr_bias(25'h020000),
        .cfg_addr_output(25'h030000),
        .start(start_ce), .done(done_ce), .busy(busy_ce),
        .ddr_rd_addr(ce_rd_addr), .ddr_rd_data(ddr_rd_data), .ddr_rd_en(ce_rd_en),
        .ddr_wr_addr(ce_wr_addr), .ddr_wr_data(ce_wr_data), .ddr_wr_en(ce_wr_en)
    );

    logic signed [7:0] input_data [0:N_INPUT-1];
    logic signed [7:0] weights [0:863];
    logic signed [31:0] bias_vals [0:31];
    logic signed [7:0] golden [0:N_OUTPUT-1];

    initial begin
        $readmemh("tb/golden_mem/mini_input.mem", input_data);
        $readmemh("tb/golden_mem/layer005_weights.mem", weights);
        $readmemh("tb/golden_mem/layer005_bias.mem", bias_vals);
        $readmemh("tb/golden_mem/mini_output.mem", golden);
    end

    integer i, m, oh, ow, n_pass, n_fail;
    logic [7:0] result_byte;
    logic signed [7:0] expected;
    integer timeout_cnt;

    initial begin
        $dumpfile("tb_conv_engine_mini.vcd");
        $dumpvars(0, tb_conv_engine_mini);

        clk=0; rst_n=0; start_ce=0; engine_active=0;
        tb_wr_addr=0; tb_wr_data=0; tb_wr_en=0;

        #20 rst_n=1;
        @(posedge clk); @(posedge clk);

        // Cargar input en DDR
        for (i = 0; i < N_INPUT; i++) begin
            @(posedge clk);
            tb_wr_addr = i; tb_wr_data = input_data[i]; tb_wr_en = 1;
        end
        @(posedge clk); tb_wr_en = 0;

        // Cargar pesos
        for (i = 0; i < 864; i++) begin
            @(posedge clk);
            tb_wr_addr = 25'h010000 + i; tb_wr_data = weights[i]; tb_wr_en = 1;
        end
        @(posedge clk); tb_wr_en = 0;

        // Cargar bias
        for (m = 0; m < 32; m++) begin
            for (int b = 0; b < 4; b++) begin
                @(posedge clk);
                tb_wr_addr = 25'h020000 + m*4 + b;
                tb_wr_data = (bias_vals[m] >> (b*8)) & 8'hFF;
                tb_wr_en = 1;
            end
        end
        @(posedge clk); tb_wr_en = 0;

        $display("");
        $display("=== Conv Engine Mini (8x8, 3->32ch) ===");
        $display("  Datos cargados en DDR");

        // START
        engine_active = 1;
        @(posedge clk); start_ce = 1;
        @(posedge clk); start_ce = 0;

        // Esperar done (con timeout)
        timeout_cnt = 0;
        while (!done_ce && timeout_cnt < 5000000) begin
            @(posedge clk);
            timeout_cnt++;
        end

        engine_active = 0;

        if (timeout_cnt >= 5000000) begin
            $display("  TIMEOUT — FSM colgada en estado %0d", u_ce.state);
            $display("  oh=%0d ow=%0d kh=%0d kw=%0d ic=%0d rq_ch=%0d",
                     u_ce.oh, u_ce.ow, u_ce.kh, u_ce.kw, u_ce.ic, u_ce.rq_ch);
            $finish;
        end

        $display("  DONE en %0d ciclos", timeout_cnt);
        $display("  DDR leidos: %0d bytes, escritos: %0d bytes", ddr_br, ddr_bw);

        // Verificar
        n_pass = 0; n_fail = 0;
        for (oh = 0; oh < H_IN; oh++) begin
            for (m = 0; m < 32; m++) begin
                for (ow = 0; ow < W_IN; ow++) begin
                    result_byte = u_ddr.mem[25'h030000 + m*H_IN*W_IN + oh*W_IN + ow];
                    expected = golden[m*H_IN*W_IN + oh*W_IN + ow];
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
        end

        $display("  Resultado: %0d/%0d %s", n_pass, N_OUTPUT,
                 (n_fail==0) ? "PASS" : "FAIL");
        $display("");
        $finish;
    end

endmodule

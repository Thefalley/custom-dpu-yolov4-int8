// tb_conv_engine_32x32.sv — Conv engine con imagen 32x32 real
// 32×32 × 32 filtros = 32,768 valores. Factible en Icarus.

`timescale 1ns / 1ps

module tb_conv_engine_32x32;

    localparam N_MAC = 32;
    localparam H_IN = 32, W_IN = 32, C_IN = 3;
    localparam N_INPUT = C_IN * H_IN * W_IN;  // 3072
    localparam N_OUTPUT = 32 * 32 * 32;       // 32768

    logic clk, rst_n;
    always #5 clk = ~clk;

    logic [24:0] ce_rda, ce_wra;
    logic [7:0] ce_wrd, ddr_rdd;
    logic ce_rde, ce_wre;
    logic [24:0] tb_wa; logic [7:0] tb_wd; logic tb_we; logic ea;
    logic [24:0] dwa; logic [7:0] dwd; logic dwe;
    assign dwa = ea ? ce_wra : tb_wa;
    assign dwd = ea ? ce_wrd : tb_wd;
    assign dwe = ea ? ce_wre : tb_we;
    logic [31:0] dbr, dbw;

    ddr_model #(.DDR_SIZE(512*1024)) u_ddr (
        .clk(clk), .rst_n(rst_n),
        .wr_addr(dwa), .wr_data(dwd), .wr_en(dwe),
        .rd_addr(ce_rda), .rd_data(ddr_rdd), .rd_en(ce_rde),
        .total_bytes_read(dbr), .total_bytes_written(dbw)
    );

    logic start_ce, done_ce, busy_ce;

    conv_engine #(.N_MAC(N_MAC)) u_ce (
        .clk(clk), .rst_n(rst_n),
        .cfg_c_in(10'd3), .cfg_c_out(10'd32),
        .cfg_h_in(10'd32), .cfg_w_in(10'd32),
        .cfg_ksize(2'd2), .cfg_stride(1'd0), .cfg_pad(1'd1),
        .cfg_x_zp(-9'sd128), .cfg_w_zp(8'sd0),
        .cfg_M0(32'h2728529e), .cfg_n_shift(6'd37), .cfg_y_zp(-8'sd17),
        .cfg_addr_input(25'h000000),
        .cfg_addr_weights(25'h010000),
        .cfg_addr_bias(25'h020000),
        .cfg_addr_output(25'h030000),
        .start(start_ce), .done(done_ce), .busy(busy_ce),
        .ddr_rd_addr(ce_rda), .ddr_rd_data(ddr_rdd), .ddr_rd_en(ce_rde),
        .ddr_wr_addr(ce_wra), .ddr_wr_data(ce_wrd), .ddr_wr_en(ce_wre)
    );

    logic signed [7:0] input_act [0:N_INPUT-1];
    logic signed [7:0] weights [0:863];
    logic signed [31:0] bias_vals [0:31];
    logic signed [7:0] golden [0:N_OUTPUT-1];

    initial begin
        $readmemh("tb/golden_mem/crop32_input.mem", input_act);
        $readmemh("tb/golden_mem/layer005_weights.mem", weights);
        $readmemh("tb/golden_mem/layer005_bias.mem", bias_vals);
        $readmemh("tb/golden_mem/crop32_output.mem", golden);
    end

    integer i, m, oh, ow, n_pass, n_fail;
    logic signed [7:0] expected;

    initial begin
        clk=0; rst_n=0; start_ce=0; ea=0; tb_wa=0; tb_wd=0; tb_we=0;
        #20 rst_n=1; @(posedge clk); @(posedge clk);

        // Cargar datos
        for (i=0; i<N_INPUT; i++) begin
            @(posedge clk); tb_wa=i; tb_wd=input_act[i]; tb_we=1;
        end
        @(posedge clk); tb_we=0;

        for (i=0; i<864; i++) begin
            @(posedge clk); tb_wa=25'h010000+i; tb_wd=weights[i]; tb_we=1;
        end
        @(posedge clk); tb_we=0;

        for (m=0; m<32; m++) for (int b=0; b<4; b++) begin
            @(posedge clk); tb_wa=25'h020000+m*4+b;
            tb_wd=(bias_vals[m]>>(b*8))&8'hFF; tb_we=1;
        end
        @(posedge clk); tb_we=0;

        $display("=== Conv Engine 32x32 (imagen real) ===");
        ea=1; @(posedge clk); start_ce=1; @(posedge clk); start_ce=0;

        while (!done_ce) @(posedge clk);

        $display("  DONE. DDR R=%0d W=%0d", dbr, dbw);

        // Verificar
        n_pass=0; n_fail=0;
        for (oh=0; oh<32; oh++) begin
            for (m=0; m<32; m++) begin
                for (ow=0; ow<32; ow++) begin
                    expected = golden[m*32*32 + oh*32 + ow];
                    if ($signed(u_ddr.mem[25'h030000 + m*32*32 + oh*32 + ow]) == expected)
                        n_pass++;
                    else begin
                        if (n_fail < 5)
                            $display("  FAIL oh=%0d ch=%0d ow=%0d: got %0d exp %0d",
                                oh, m, ow,
                                $signed(u_ddr.mem[25'h030000 + m*32*32 + oh*32 + ow]),
                                expected);
                        n_fail++;
                    end
                end
            end
        end

        $display("  Resultado: %0d/%0d %s", n_pass, N_OUTPUT,
                 (n_fail==0) ? "PASS" : "FAIL");
        $finish;
    end

endmodule

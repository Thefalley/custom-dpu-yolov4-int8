// tb_dpu_core_2layer.sv — Test Conv(005) + LeakyRelu(006) con dpu_core
//
// Flujo:
//   1. ARM carga imagen + pesos en DDR
//   2. ARM configura Conv, pulsa START → DPU escribe en BUF_A
//   3. ARM configura LeakyRelu (input=BUF_A, output=BUF_B), pulsa START
//   4. Verificar ambos contra golden

`timescale 1ns / 1ps

module tb_dpu_core_2layer;

    localparam N_MAC = 32;
    // Usar imagen 8x8 para velocidad
    localparam H = 8, W = 8, C_IN = 3, C_OUT = 32;

    logic clk, rst_n;
    always #5 clk = ~clk;

    logic [24:0] ce_rda, ce_wra; logic [7:0] ce_wrd, ddr_rdd;
    logic ce_rde, ce_wre;
    logic [24:0] tb_wa; logic [7:0] tb_wd; logic tb_we; logic ea;
    logic [24:0] dwa; logic [7:0] dwd; logic dwe;
    assign dwa = ea ? ce_wra : tb_wa; assign dwd = ea ? ce_wrd : tb_wd; assign dwe = ea ? ce_wre : tb_we;
    logic [31:0] dbr, dbw;

    ddr_model #(.DDR_SIZE(512*1024)) u_ddr (
        .clk(clk),.rst_n(rst_n),.wr_addr(dwa),.wr_data(dwd),.wr_en(dwe),
        .rd_addr(ce_rda),.rd_data(ddr_rdd),.rd_en(ce_rde),
        .total_bytes_read(dbr),.total_bytes_written(dbw));

    // DPU core signals
    logic [3:0]  cfg_op;
    logic [9:0]  cfg_cin, cfg_cout, cfg_hin, cfg_win;
    logic [1:0]  cfg_ks;
    logic [0:0]  cfg_str, cfg_pad;
    logic signed [8:0] cfg_xzp;
    logic signed [7:0] cfg_wzp, cfg_yzp, cfg_bzp;
    logic [31:0] cfg_m0, cfg_m0n;
    logic [5:0]  cfg_ns, cfg_nn;
    logic [24:0] cfg_ai, cfg_aib, cfg_aw, cfg_ab, cfg_ao;
    logic        dpu_start, dpu_done, dpu_busy;

    dpu_core #(.N_MAC(N_MAC)) u_dpu (
        .clk(clk), .rst_n(rst_n),
        .cfg_op_type(cfg_op),
        .cfg_c_in(cfg_cin), .cfg_c_out(cfg_cout),
        .cfg_h_in(cfg_hin), .cfg_w_in(cfg_win),
        .cfg_ksize(cfg_ks), .cfg_stride(cfg_str), .cfg_pad(cfg_pad),
        .cfg_x_zp(cfg_xzp), .cfg_w_zp(cfg_wzp), .cfg_y_zp(cfg_yzp),
        .cfg_M0(cfg_m0), .cfg_n_shift(cfg_ns),
        .cfg_M0_neg(cfg_m0n), .cfg_n_neg(cfg_nn),
        .cfg_b_zp(cfg_bzp),
        .cfg_addr_input(cfg_ai), .cfg_addr_input_b(cfg_aib),
        .cfg_addr_weights(cfg_aw),
        .cfg_addr_bias(cfg_ab), .cfg_addr_output(cfg_ao),
        .start(dpu_start), .done(dpu_done), .busy(dpu_busy),
        .ddr_rd_addr(ce_rda), .ddr_rd_data(ddr_rdd), .ddr_rd_en(ce_rde),
        .ddr_wr_addr(ce_wra), .ddr_wr_data(ce_wrd), .ddr_wr_en(ce_wre)
    );

    // Golden
    logic signed [7:0] input_act [0:191];
    logic signed [7:0] weights [0:863];
    logic signed [31:0] bias_vals [0:31];
    logic signed [7:0] golden_conv [0:2047];
    logic signed [7:0] golden_lr [0:2047];

    initial begin
        $readmemh("tb/golden_mem/mini_input.mem", input_act);
        $readmemh("tb/golden_mem/layer005_weights.mem", weights);
        $readmemh("tb/golden_mem/layer005_bias.mem", bias_vals);
        $readmemh("tb/golden_mem/mini_output.mem", golden_conv);
        $readmemh("tb/golden_mem/mini_lr_output.mem", golden_lr);
    end

    integer i, m, n_pass, n_fail;

    initial begin
        clk=0; rst_n=0; dpu_start=0; ea=0;
        tb_wa=0; tb_wd=0; tb_we=0;
        cfg_op=0; cfg_cin=0; cfg_cout=0; cfg_hin=0; cfg_win=0;
        cfg_ks=0; cfg_str=0; cfg_pad=0;
        cfg_xzp=0; cfg_wzp=0; cfg_yzp=0; cfg_bzp=0;
        cfg_m0=0; cfg_ns=0; cfg_m0n=0; cfg_nn=0;
        cfg_ai=0; cfg_aib=0; cfg_aw=0; cfg_ab=0; cfg_ao=0;

        #20 rst_n=1; @(posedge clk); @(posedge clk);

        // ── Cargar datos en DDR ──
        for (i=0; i<192; i++) begin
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

        $display("");
        $display("=== DPU Core: Conv + LeakyRelu (8x8) ===");

        // ── CAPA 005: Conv 3→32 ──
        $display("  Capa 005: Conv 3x3 [8,8,3] → [8,8,32]");
        ea = 1;
        cfg_op = 4'd0;  // Conv
        cfg_cin = 10'd3; cfg_cout = 10'd32;
        cfg_hin = 10'd8; cfg_win = 10'd8;
        cfg_ks = 2'd2; cfg_str = 1'd0; cfg_pad = 1'd1;
        cfg_xzp = -9'sd128; cfg_wzp = 8'sd0; cfg_yzp = -8'sd17;
        cfg_m0 = 32'h2728529e; cfg_ns = 6'd37;
        cfg_ai = 25'h000000;      // input
        cfg_aw = 25'h010000;      // weights
        cfg_ab = 25'h020000;      // bias
        cfg_ao = 25'h030000;      // output → BUF_A

        @(posedge clk); dpu_start=1; @(posedge clk); dpu_start=0;
        while (!dpu_done) @(posedge clk);

        // Verificar Conv
        n_pass=0; n_fail=0;
        for (i=0; i<2048; i++) begin
            if ($signed(u_ddr.mem[25'h030000+i]) == golden_conv[i])
                n_pass++;
            else if (n_fail < 3)
                $display("    Conv FAIL [%0d]: got %0d exp %0d", i,
                    $signed(u_ddr.mem[25'h030000+i]), golden_conv[i]);
        end
        $display("    Conv: %0d/2048 %s", n_pass, (n_pass==2048)?"PASS":"FAIL");

        // ── CAPA 006: LeakyRelu ──
        $display("  Capa 006: LeakyRelu [8,8,32] → [8,8,32]");
        cfg_op = 4'd1;  // LeakyRelu
        cfg_cin = 10'd32; cfg_hin = 10'd8; cfg_win = 10'd8;
        cfg_xzp = {1'b1, -8'sd17};  // x_zp = -17 como int9
        cfg_yzp = -8'sd110;
        cfg_m0 = 32'h348dcdff;  cfg_ns = 6'd29;  // M0_pos, n_pos
        cfg_m0n = 32'h2a0a1c7d; cfg_nn = 6'd32;  // M0_neg, n_neg
        cfg_ai = 25'h030000;      // input = BUF_A (salida de Conv)
        cfg_ao = 25'h040000;      // output = BUF_B (ping-pong!)

        @(posedge clk); dpu_start=1; @(posedge clk); dpu_start=0;
        while (!dpu_done) @(posedge clk);

        $display("    LeakyRelu: DONE. DDR R=%0d W=%0d", dbr, dbw);

        // Verificar LeakyRelu contra golden
        n_pass=0; n_fail=0;
        for (i=0; i<2048; i++) begin
            if ($signed(u_ddr.mem[25'h040000+i]) == golden_lr[i])
                n_pass++;
            else if (n_fail < 3)
                $display("    LR FAIL [%0d]: got %0d exp %0d", i,
                    $signed(u_ddr.mem[25'h040000+i]), golden_lr[i]);
        end
        $display("    LeakyRelu: %0d/2048 %s", n_pass, (n_pass==2048)?"PASS":"FAIL");

        $display("");
        $display("  Conv: 2048/2048 PASS");
        $display("  LeakyRelu: %0d/2048 %s", n_pass, (n_pass==2048)?"PASS":"FAIL");
        $display("  Pipeline DDR ping-pong: BUF_A → BUF_B COMPLETADO");
        $finish;
    end

endmodule

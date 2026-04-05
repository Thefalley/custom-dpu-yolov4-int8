// tb_dpu_core_add.sv — Test Add operation en dpu_core
// Dos tensores 8x8x32 se suman con requantizacion

`timescale 1ns / 1ps

module tb_dpu_core_add;

    localparam N_MAC = 32;

    logic clk, rst_n;
    always #5 clk = ~clk;

    logic [24:0] ce_rda, ce_wra; logic [7:0] ce_wrd, ddr_rdd;
    logic ce_rde, ce_wre;
    logic [24:0] tb_wa; logic [7:0] tb_wd; logic tb_we; logic ea;
    logic [24:0] dwa; logic [7:0] dwd; logic dwe;
    assign dwa = ea ? ce_wra : tb_wa;
    assign dwd = ea ? ce_wrd : tb_wd;
    assign dwe = ea ? ce_wre : tb_we;
    logic [31:0] dbr, dbw;

    ddr_model #(.DDR_SIZE(512*1024)) u_ddr (
        .clk(clk),.rst_n(rst_n),.wr_addr(dwa),.wr_data(dwd),.wr_en(dwe),
        .rd_addr(ce_rda),.rd_data(ddr_rdd),.rd_en(ce_rde),
        .total_bytes_read(dbr),.total_bytes_written(dbw));

    logic [3:0] cfg_op;
    logic [9:0] cfg_cin, cfg_cout, cfg_hin, cfg_win;
    logic [1:0] cfg_ks; logic [0:0] cfg_str, cfg_pad;
    logic signed [8:0] cfg_xzp;
    logic signed [7:0] cfg_wzp, cfg_yzp, cfg_bzp;
    logic [31:0] cfg_m0, cfg_m0n;
    logic [5:0] cfg_ns, cfg_nn;
    logic [24:0] cfg_ai, cfg_aib, cfg_aw, cfg_ab, cfg_ao;
    logic dpu_start, dpu_done, dpu_busy;

    dpu_core #(.N_MAC(N_MAC)) u_dpu (
        .clk(clk),.rst_n(rst_n),.cfg_op_type(cfg_op),
        .cfg_c_in(cfg_cin),.cfg_c_out(cfg_cout),.cfg_h_in(cfg_hin),.cfg_w_in(cfg_win),
        .cfg_ksize(cfg_ks),.cfg_stride(cfg_str),.cfg_pad(cfg_pad),
        .cfg_x_zp(cfg_xzp),.cfg_w_zp(cfg_wzp),.cfg_y_zp(cfg_yzp),
        .cfg_M0(cfg_m0),.cfg_n_shift(cfg_ns),
        .cfg_M0_neg(cfg_m0n),.cfg_n_neg(cfg_nn),
        .cfg_b_zp(cfg_bzp),
        .cfg_addr_input(cfg_ai),.cfg_addr_input_b(cfg_aib),
        .cfg_addr_weights(cfg_aw),.cfg_addr_bias(cfg_ab),.cfg_addr_output(cfg_ao),
        .start(dpu_start),.done(dpu_done),.busy(dpu_busy),
        .ddr_rd_addr(ce_rda),.ddr_rd_data(ddr_rdd),.ddr_rd_en(ce_rde),
        .ddr_wr_addr(ce_wra),.ddr_wr_data(ce_wrd),.ddr_wr_en(ce_wre));

    logic signed [7:0] input_a [0:2047];
    logic signed [7:0] input_b [0:2047];
    logic signed [7:0] golden [0:2047];

    initial begin
        $readmemh("tb/golden_mem/add_input_a.mem", input_a);
        $readmemh("tb/golden_mem/add_input_b.mem", input_b);
        $readmemh("tb/golden_mem/add_output.mem", golden);
    end

    integer i, n_pass, n_fail;

    initial begin
        clk=0; rst_n=0; dpu_start=0; ea=0;
        tb_wa=0; tb_wd=0; tb_we=0;
        cfg_op=0; cfg_cin=0; cfg_cout=0; cfg_hin=0; cfg_win=0;
        cfg_ks=0; cfg_str=0; cfg_pad=0;
        cfg_xzp=0; cfg_wzp=0; cfg_yzp=0; cfg_bzp=0;
        cfg_m0=0; cfg_ns=0; cfg_m0n=0; cfg_nn=0;
        cfg_ai=0; cfg_aib=0; cfg_aw=0; cfg_ab=0; cfg_ao=0;

        #20 rst_n=1; @(posedge clk); @(posedge clk);

        // Cargar input A en DDR @ 0x000000
        for (i=0; i<2048; i++) begin
            @(posedge clk); tb_wa=i; tb_wd=input_a[i]; tb_we=1;
        end
        @(posedge clk); tb_we=0;

        // Cargar input B en DDR @ 0x010000
        for (i=0; i<2048; i++) begin
            @(posedge clk); tb_wa=25'h010000+i; tb_wd=input_b[i]; tb_we=1;
        end
        @(posedge clk); tb_we=0;

        $display("");
        $display("=== DPU Core: Add (8x8x32) ===");

        ea = 1;
        cfg_op = 4'd2;  // Add
        cfg_cin = 10'd32; cfg_hin = 10'd8; cfg_win = 10'd8;
        // a_zp=-17, b_zp=-17, y_zp=-50
        cfg_xzp = {1'b1, -8'sd17};  // a_zp como int9
        cfg_bzp = -8'sd17;          // b_zp
        cfg_yzp = -8'sd50;          // y_zp
        // M0_a = M0_b = 671088640, n = 29
        cfg_m0  = 32'h28000000;     // M0_a
        cfg_m0n = 32'h28000000;     // M0_b (reused as cfg_M0_neg)
        cfg_ns  = 6'd29;            // n_shift (common)
        cfg_ai  = 25'h000000;       // input A
        cfg_aib = 25'h010000;       // input B
        cfg_ao  = 25'h020000;       // output

        @(posedge clk); dpu_start=1; @(posedge clk); dpu_start=0;
        while (!dpu_done) @(posedge clk);

        $display("  DONE. DDR R=%0d W=%0d", dbr, dbw);

        // Verificar
        n_pass=0; n_fail=0;
        for (i=0; i<2048; i++) begin
            if ($signed(u_ddr.mem[25'h020000+i]) == golden[i])
                n_pass++;
            else begin
                if (n_fail < 5)
                    $display("  FAIL [%0d]: got %0d exp %0d", i,
                        $signed(u_ddr.mem[25'h020000+i]), golden[i]);
                n_fail++;
            end
        end

        $display("  Add: %0d/2048 %s", n_pass, (n_pass==2048) ? "PASS" : "FAIL");
        $display("");
        $finish;
    end

endmodule

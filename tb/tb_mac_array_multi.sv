// tb_mac_array_multi.sv — Test MAC array con 8 pixeles diversos
// Verifica 8 pixeles x 32 filtros = 256 acumuladores + 256 requantizaciones

`timescale 1ns / 1ps

module tb_mac_array_multi;

    localparam N_MAC = 32;
    localparam N_PIX = 8;
    localparam N_STEPS = 27;

    logic clk, rst_n;
    logic signed [8:0] a_in;
    logic [N_MAC*8-1:0] b_packed;
    logic [N_MAC*32-1:0] bias_packed;
    logic valid_in, load_bias, clear;
    logic [N_MAC*32-1:0] acc_packed;
    logic valid_out;

    mac_array #(.N_MAC(N_MAC)) uut (.*);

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

    // Golden data
    logic signed [31:0] golden_acc [0:N_PIX*N_MAC-1];
    logic signed [7:0]  golden_out [0:N_PIX*N_MAC-1];
    logic signed [7:0]  weights [0:863];
    logic signed [31:0] bias_vals [0:31];
    logic signed [8:0]  act_shifted [0:N_PIX*N_STEPS-1];  // 8 pixeles x 27

    initial begin
        $readmemh("tb/golden_mem/multi_pixel_acc.mem", golden_acc);
        $readmemh("tb/golden_mem/multi_pixel_out.mem", golden_out);
        $readmemh("tb/golden_mem/layer005_weights.mem", weights);
        $readmemh("tb/golden_mem/layer005_bias.mem", bias_vals);
        $readmemh("tb/golden_mem/multi_pixel_act_shifted.mem", act_shifted);
    end

    integer px, m, kh, kw, ic, step, w_idx, act_idx;
    integer n_pass, n_fail;
    logic signed [31:0] acc_m;

    initial begin
        clk=0; rst_n=0; a_in=0; b_packed=0; bias_packed=0;
        valid_in=0; load_bias=0; clear=0;
        rq_acc=0; rq_vi=0;

        #20 rst_n=1;
        @(posedge clk); @(posedge clk);

        n_pass=0; n_fail=0;

        $display("");
        $display("=== MAC Array multi-pixel: %0d pixeles x %0d filtros ===", N_PIX, N_MAC);

        for (px = 0; px < N_PIX; px++) begin
            // Clear
            clear=1; @(posedge clk); clear=0; @(posedge clk);

            // Load bias
            for (m=0; m<N_MAC; m++)
                bias_packed[m*32 +: 32] = bias_vals[m];
            load_bias=1; @(posedge clk); load_bias=0; @(posedge clk);

            // 27 MAC steps
            step = 0;
            for (kh=0; kh<3; kh++) begin
                for (kw=0; kw<3; kw++) begin
                    for (ic=0; ic<3; ic++) begin
                        // Activacion shifted de este pixel
                        // .mem almacena en orden (kh, kw, ic)
                        act_idx = px * N_STEPS + kh * 9 + kw * 3 + ic;
                        a_in = act_shifted[act_idx];

                        // Peso de cada filtro
                        for (m=0; m<N_MAC; m++) begin
                            w_idx = m * 27 + ic * 9 + kh * 3 + kw;
                            b_packed[m*8 +: 8] = weights[w_idx];
                        end

                        valid_in=1; @(posedge clk); valid_in=0; @(posedge clk);
                        step++;
                    end
                end
            end

            // Esperar pipeline MAC (2 etapas) + margen
            @(posedge clk); @(posedge clk); @(posedge clk); @(posedge clk);

            // Verificar 32 acumuladores + requantize
            for (m=0; m<N_MAC; m++) begin
                acc_m = $signed(acc_packed[m*32 +: 32]);
                if (acc_m == golden_acc[px*N_MAC + m]) begin
                    rq_acc = acc_m; rq_vi=1;
                    @(posedge clk); rq_vi=0;
                    while (!rq_vo) @(posedge clk);
                    if (rq_out == golden_out[px*N_MAC + m])
                        n_pass++;
                    else begin
                        $display("  px%0d f%0d: requant FAIL got %0d exp %0d",
                                 px, m, rq_out, golden_out[px*N_MAC+m]);
                        n_fail++;
                    end
                end else begin
                    $display("  px%0d f%0d: acc FAIL got %0d exp %0d",
                             px, m, acc_m, golden_acc[px*N_MAC+m]);
                    n_fail++;
                end
            end
        end

        $display("");
        $display("  Resultado: %0d/%0d PASS, %0d FAIL", n_pass, N_PIX*N_MAC, n_fail);
        if (n_fail==0)
            $display("  PASS — MAC array verificado: esquinas, bordes y centro");
        $display("");
        $finish;
    end

endmodule

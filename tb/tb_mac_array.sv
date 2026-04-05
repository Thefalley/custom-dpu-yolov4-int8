// tb_mac_array.sv — Test MAC array con vectores empaquetados
// Verifica pixel (0,0) de layer_005: 32 filtros x 27 MACs

`timescale 1ns / 1ps

module tb_mac_array;

    localparam N_MAC = 32;

    logic clk, rst_n;
    logic signed [8:0] a_in;
    logic [N_MAC*8-1:0]  b_packed;
    logic [N_MAC*32-1:0] bias_packed;
    logic valid_in, load_bias, clear;
    logic [N_MAC*32-1:0] acc_packed;
    logic valid_out;

    mac_array #(.N_MAC(N_MAC)) uut (.*);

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

    // Golden
    logic signed [31:0] golden_acc [0:31];
    logic signed [7:0]  golden_out [0:31];
    logic signed [7:0]  weights [0:863];
    logic signed [31:0] bias_vals [0:31];

    initial begin
        $readmemh("tb/golden_mem/layer005_pixel00_acc.mem", golden_acc);
        $readmemh("tb/golden_mem/layer005_pixel00_out.mem", golden_out);
        $readmemh("tb/golden_mem/layer005_weights.mem", weights);
        $readmemh("tb/golden_mem/layer005_bias.mem", bias_vals);
    end

    // Activaciones shifted para pixel (0,0)
    // Padding en esquina: solo (1,1)(1,2)(2,1)(2,2) tienen datos
    // x_int8 = 0 para todos los pixeles, x_zp = -128
    // shifted = 0 - (-128) = 128 para datos, 0 para padding
    logic signed [8:0] pix_act [0:26];
    initial begin
        // [ic][kh][kw] flattened: ic varies fastest in inner loop
        // Pero el orden del loop es kh, kw, ic (como en Python)
        // Canal R fila 0: pad
        pix_act[0]=0; pix_act[1]=0; pix_act[2]=0;
        // Canal R fila 1: pad, dato, dato
        pix_act[3]=0; pix_act[4]=128; pix_act[5]=128;
        // Canal R fila 2
        pix_act[6]=0; pix_act[7]=128; pix_act[8]=128;
        // Canal G
        pix_act[9]=0;  pix_act[10]=0;   pix_act[11]=0;
        pix_act[12]=0; pix_act[13]=128; pix_act[14]=128;
        pix_act[15]=0; pix_act[16]=128; pix_act[17]=128;
        // Canal B
        pix_act[18]=0; pix_act[19]=0;   pix_act[20]=0;
        pix_act[21]=0; pix_act[22]=128; pix_act[23]=128;
        pix_act[24]=0; pix_act[25]=128; pix_act[26]=128;
    end

    integer m, kh, kw, ic, step, w_idx;
    integer n_pass, n_fail;
    logic signed [31:0] acc_m;

    initial begin
        clk=0; rst_n=0; a_in=0; b_packed=0; bias_packed=0;
        valid_in=0; load_bias=0; clear=0;
        rq_acc=0; rq_vi=0;

        #20 rst_n=1;
        @(posedge clk); @(posedge clk);

        // Clear
        clear=1; @(posedge clk); clear=0; @(posedge clk);

        // Load bias (empaquetar 32 bias en el vector)
        for (m=0; m<N_MAC; m++)
            bias_packed[m*32 +: 32] = bias_vals[m];
        load_bias=1; @(posedge clk); load_bias=0; @(posedge clk);

        // Feed 27 MAC steps: kh, kw, ic (Python order)
        step = 0;
        for (kh=0; kh<3; kh++) begin
            for (kw=0; kw<3; kw++) begin
                for (ic=0; ic<3; ic++) begin
                    // Activacion broadcast
                    a_in = pix_act[ic*9 + kh*3 + kw];

                    // Peso de cada filtro: w[oc, ic, kh, kw]
                    // OIHW flat: oc*27 + ic*9 + kh*3 + kw
                    for (m=0; m<N_MAC; m++) begin
                        w_idx = m*27 + ic*9 + kh*3 + kw;
                        b_packed[m*8 +: 8] = weights[w_idx];
                    end

                    valid_in=1; @(posedge clk); valid_in=0; @(posedge clk);
                    step++;
                end
            end
        end

        @(posedge clk); @(posedge clk);

        // Verificar
        $display("");
        $display("=== MAC Array: pixel (0,0) x 32 filtros ===");

        n_pass=0; n_fail=0;
        for (m=0; m<N_MAC; m++) begin
            acc_m = acc_packed[m*32 +: 32];
            if (acc_m == golden_acc[m]) begin
                // Requantize
                rq_acc = acc_m; rq_vi=1;
                @(posedge clk); rq_vi=0; @(posedge clk);
                if (rq_out == golden_out[m])
                    n_pass++;
                else begin
                    $display("  f%0d: acc OK=%0d, requant FAIL got %0d exp %0d",
                             m, acc_m, rq_out, golden_out[m]);
                    n_fail++;
                end
            end else begin
                $display("  f%0d: acc FAIL got %0d exp %0d", m, acc_m, golden_acc[m]);
                n_fail++;
            end
        end

        $display("  Resultado: %0d/32 PASS, %0d FAIL", n_pass, n_fail);
        if (n_fail==0) $display("  PASS");
        $display("");
        $finish;
    end

endmodule

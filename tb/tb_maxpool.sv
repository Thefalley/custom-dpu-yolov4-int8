// tb_maxpool.sv — Test MaxPool 5x5 con 1 canal de layer_187
//
// Input: [13,13] int8 con padding 2 → ventana 5x5 stride 1
// Output: [13,13] int8

`timescale 1ns / 1ps

module tb_maxpool;

    logic clk, rst_n;
    logic signed [7:0] x_in;
    logic valid_in, clear;
    logic signed [7:0] max_out;
    logic valid_out;

    maxpool_unit uut (.*);

    always #5 clk = ~clk;

    localparam H = 13;
    localparam W = 13;
    localparam KH = 5;
    localparam KW = 5;
    localparam PAD = 2;

    logic signed [7:0] input_data [0:H*W-1];
    logic signed [7:0] golden_data [0:H*W-1];

    initial begin
        $readmemh("tb/golden_mem/layer187_pool_in_ch0.mem", input_data);
        $readmemh("tb/golden_mem/layer187_pool_out_ch0.mem", golden_data);
    end

    integer oh, ow, kh, kw, ih, iw;
    integer n_pass, n_fail;
    logic signed [7:0] pixel_val;

    initial begin
        clk=0; rst_n=0; x_in=0; valid_in=0; clear=0;

        #20 rst_n=1;
        @(posedge clk); @(posedge clk);

        n_pass=0; n_fail=0;

        $display("");
        $display("=== MaxPool 5x5: 1 canal de layer_187 [13x13] ===");

        for (oh=0; oh<H; oh++) begin
            for (ow=0; ow<W; ow++) begin
                // Clear para nueva ventana
                clear=1; @(posedge clk); clear=0;

                // Alimentar 25 valores de la ventana 5x5
                for (kh=0; kh<KH; kh++) begin
                    for (kw=0; kw<KW; kw++) begin
                        ih = oh + kh - PAD;
                        iw = ow + kw - PAD;

                        if (ih < 0 || ih >= H || iw < 0 || iw >= W)
                            pixel_val = -8'sd128;  // padding
                        else
                            pixel_val = input_data[ih * W + iw];

                        @(posedge clk);
                        x_in = pixel_val;
                        valid_in = 1;
                    end
                end
                @(posedge clk);
                valid_in = 0;

                @(posedge clk);

                // Verificar
                if (max_out == golden_data[oh*W + ow])
                    n_pass++;
                else begin
                    if (n_fail < 5)
                        $display("  FAIL (%0d,%0d): got %0d exp %0d",
                                 oh, ow, max_out, golden_data[oh*W+ow]);
                    n_fail++;
                end
            end
        end

        $display("  Resultado: %0d/169 PASS, %0d FAIL", n_pass, n_fail);
        if (n_fail==0) $display("  PASS");
        $display("");
        $finish;
    end

endmodule

// tb_leaky_relu.sv — Test LeakyRelu con 1024 valores de layer_006

`timescale 1ns / 1ps

module tb_leaky_relu;

    logic clk, rst_n;
    logic signed [7:0] x_in;
    logic valid_in;
    logic signed [7:0] x_zp, y_zp;
    logic [31:0] M0_pos, M0_neg;
    logic [5:0] n_pos, n_neg;
    logic signed [7:0] y_out;
    logic valid_out;

    leaky_relu uut (.*);

    always #5 clk = ~clk;

    logic signed [7:0] input_data [0:1023];
    logic signed [7:0] golden_data [0:1023];

    initial begin
        $readmemh("tb/golden_mem/layer006_input_1k.mem", input_data);
        $readmemh("tb/golden_mem/layer006_output_1k.mem", golden_data);
    end

    integer i, n_pass, n_fail;

    initial begin
        clk=0; rst_n=0; x_in=0; valid_in=0;

        // Parametros de layer_006
        x_zp   = -8'sd17;
        y_zp   = -8'sd110;
        M0_pos = 32'h348dcdff;  // 881676063
        n_pos  = 6'd29;
        M0_neg = 32'h2a0a1c7d;  // 705340861
        n_neg  = 6'd32;

        #20 rst_n=1;
        @(posedge clk); @(posedge clk);

        n_pass=0; n_fail=0;

        $display("");
        $display("=== LeakyRelu: 1024 valores de layer_006 ===");

        for (i=0; i<1024; i++) begin
            @(posedge clk);
            x_in = input_data[i];
            valid_in = 1;

            @(posedge clk);
            valid_in = 0;

            // Esperar valid_out (4 ciclos de pipeline)
            while (!valid_out) @(posedge clk);

            if (y_out == golden_data[i])
                n_pass++;
            else begin
                if (n_fail < 5)
                    $display("  FAIL [%0d]: in=%0d -> got %0d exp %0d",
                             i, input_data[i], y_out, golden_data[i]);
                n_fail++;
            end
        end

        $display("  Resultado: %0d/1024 PASS, %0d FAIL", n_pass, n_fail);
        if (n_fail == 0)
            $display("  PASS");
        $display("");
        $finish;
    end

endmodule

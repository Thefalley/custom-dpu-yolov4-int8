// tb_elem_add.sv — Test QLinearAdd con 1024 valores de layer_017

`timescale 1ns / 1ps

module tb_elem_add;

    logic clk, rst_n;
    logic signed [7:0] a_in, b_in;
    logic valid_in;
    logic signed [7:0] a_zp, b_zp, y_zp;
    logic [31:0] M0_a, M0_b;
    logic [5:0] n_shift;
    logic signed [7:0] y_out;
    logic valid_out;

    elem_add uut (.*);

    always #5 clk = ~clk;

    logic signed [7:0] data_a [0:1023];
    logic signed [7:0] data_b [0:1023];
    logic signed [7:0] golden [0:1023];

    initial begin
        $readmemh("tb/golden_mem/layer017_add_a_1k.mem", data_a);
        $readmemh("tb/golden_mem/layer017_add_b_1k.mem", data_b);
        $readmemh("tb/golden_mem/layer017_add_out_1k.mem", golden);
    end

    integer i, n_pass, n_fail;

    initial begin
        clk=0; rst_n=0; a_in=0; b_in=0; valid_in=0;

        a_zp    = -8'sd102;
        b_zp    = -8'sd97;
        y_zp    = -8'sd102;
        M0_a    = 32'h241e2f7e;  // 605961470
        M0_b    = 32'h2aa8c39c;  // 715593500
        n_shift = 6'd30;

        #20 rst_n=1;
        @(posedge clk); @(posedge clk);

        n_pass=0; n_fail=0;

        $display("");
        $display("=== QLinearAdd: 1024 valores de layer_017 ===");

        for (i=0; i<1024; i++) begin
            @(posedge clk);
            a_in = data_a[i];
            b_in = data_b[i];
            valid_in = 1;
            @(posedge clk);
            valid_in = 0;

            // Esperar valid_out (5 ciclos de pipeline)
            while (!valid_out) @(posedge clk);

            if (y_out == golden[i])
                n_pass++;
            else begin
                if (n_fail < 5)
                    $display("  FAIL [%0d]: a=%0d b=%0d -> got %0d exp %0d",
                             i, data_a[i], data_b[i], y_out, golden[i]);
                n_fail++;
            end
        end

        $display("  Resultado: %0d/1024 PASS, %0d FAIL", n_pass, n_fail);
        if (n_fail==0) $display("  PASS");
        $display("");
        $finish;
    end

endmodule

// dpu_core.sv — Núcleo DPU completo
//
// Soporta las 6 operaciones del pipeline YOLOv4:
//   0 = QLinearConv      (conv_engine autónomo)
//   1 = QLinearLeakyRelu  (streaming DDR→DDR)
//   2 = QLinearAdd        (streaming 2 inputs DDR→DDR)
//   3 = QLinearConcat     (streaming 2 inputs DDR→DDR) [TODO]
//   4 = MaxPool           (streaming DDR→DDR) [TODO]
//   5 = Resize nearest    (streaming DDR→DDR) [TODO]
//
// El ARM configura registros, pulsa START, espera DONE.

module dpu_core #(
    parameter N_MAC = 32
)(
    input  logic        clk,
    input  logic        rst_n,

    // Configuracion
    input  logic [3:0]  cfg_op_type,
    input  logic [9:0]  cfg_c_in,
    input  logic [9:0]  cfg_c_out,
    input  logic [9:0]  cfg_h_in,
    input  logic [9:0]  cfg_w_in,
    input  logic [1:0]  cfg_ksize,
    input  logic [0:0]  cfg_stride,
    input  logic [0:0]  cfg_pad,
    input  logic signed [8:0]  cfg_x_zp,
    input  logic signed [7:0]  cfg_w_zp,
    input  logic signed [7:0]  cfg_y_zp,
    input  logic [31:0] cfg_M0,
    input  logic [5:0]  cfg_n_shift,
    // LeakyRelu / Add extra params
    input  logic [31:0] cfg_M0_neg,    // LR: M0_neg, Add: M0_b
    input  logic [5:0]  cfg_n_neg,     // LR: n_neg, Add: n_b
    input  logic signed [7:0] cfg_b_zp, // Add: b_zp
    // DDR addresses
    input  logic [24:0] cfg_addr_input,
    input  logic [24:0] cfg_addr_input_b,  // Add: segundo operando
    input  logic [24:0] cfg_addr_weights,
    input  logic [24:0] cfg_addr_bias,
    input  logic [24:0] cfg_addr_output,

    // Control
    input  logic        start,
    output logic        done,
    output logic        busy,

    // DDR interface
    output logic [24:0] ddr_rd_addr,
    input  logic [7:0]  ddr_rd_data,
    output logic        ddr_rd_en,
    output logic [24:0] ddr_wr_addr,
    output logic [7:0]  ddr_wr_data,
    output logic        ddr_wr_en
);

    // ── Conv engine ──
    logic [24:0] conv_rd_addr, conv_wr_addr;
    logic [7:0]  conv_wr_data;
    logic        conv_rd_en, conv_wr_en;
    logic        conv_start, conv_done, conv_busy;

    conv_engine #(.N_MAC(N_MAC)) u_conv (
        .clk(clk), .rst_n(rst_n),
        .cfg_c_in(cfg_c_in), .cfg_c_out(cfg_c_out),
        .cfg_h_in(cfg_h_in), .cfg_w_in(cfg_w_in),
        .cfg_ksize(cfg_ksize), .cfg_stride(cfg_stride), .cfg_pad(cfg_pad),
        .cfg_x_zp(cfg_x_zp), .cfg_w_zp(cfg_w_zp),
        .cfg_M0(cfg_M0), .cfg_n_shift(cfg_n_shift), .cfg_y_zp(cfg_y_zp),
        .cfg_addr_input(cfg_addr_input),
        .cfg_addr_weights(cfg_addr_weights),
        .cfg_addr_bias(cfg_addr_bias),
        .cfg_addr_output(cfg_addr_output),
        .start(conv_start), .done(conv_done), .busy(conv_busy),
        .ddr_rd_addr(conv_rd_addr), .ddr_rd_data(ddr_rd_data),
        .ddr_rd_en(conv_rd_en),
        .ddr_wr_addr(conv_wr_addr), .ddr_wr_data(conv_wr_data),
        .ddr_wr_en(conv_wr_en)
    );

    // ── LeakyRelu módulo ──
    logic signed [7:0] lr_x_in, lr_y_out;
    logic lr_vi, lr_vo;

    leaky_relu u_lr (
        .clk(clk), .rst_n(rst_n),
        .x_in(lr_x_in), .valid_in(lr_vi),
        // cfg_x_zp es int9, leaky_relu espera int8.
        // Para layer_006: x_zp=-17 cabe en int8. Truncacion segura.
        // TODO: ampliar leaky_relu.x_zp a int9 si se necesitan zp fuera de [-128,127]
        .x_zp(cfg_x_zp[7:0]), .y_zp(cfg_y_zp),
        .M0_pos(cfg_M0), .n_pos(cfg_n_shift),
        .M0_neg(cfg_M0_neg), .n_neg(cfg_n_neg),
        .y_out(lr_y_out), .valid_out(lr_vo)
    );

    // ── Add módulo ──
    logic signed [7:0] add_a_in, add_b_in, add_y_out;
    logic add_vi, add_vo;

    elem_add u_add (
        .clk(clk), .rst_n(rst_n),
        .a_in(add_a_in), .b_in(add_b_in), .valid_in(add_vi),
        .a_zp(cfg_x_zp[7:0]), .b_zp(cfg_b_zp), .y_zp(cfg_y_zp),
        .M0_a(cfg_M0), .M0_b(cfg_M0_neg),
        .n_shift(cfg_n_shift),
        .y_out(add_y_out), .valid_out(add_vo)
    );

    // ── Streaming engine FSM (LeakyRelu, Add, MaxPool, Resize) ──
    typedef enum logic [3:0] {
        ST_IDLE,
        ST_EMIT_A,
        ST_WAIT_A,
        ST_CAPTURE_A,    // capturar dato A
        ST_EMIT_B,
        ST_WAIT_B,
        ST_CAPTURE_B,    // capturar dato B
        ST_CAPTURE,      // alimentar módulo
        ST_PROCESS,      // esperar resultado
        ST_WRITE,        // escribir resultado en DDR
        ST_DONE
    } st_state_t;

    st_state_t st_state;
    logic [24:0] st_idx;
    logic [24:0] st_total;
    logic [24:0] st_rd_addr, st_wr_addr;
    logic [7:0]  st_wr_data;
    logic        st_rd_en, st_wr_en;
    logic        st_done_r;
    logic [7:0]  captured_a;  // dato A capturado de DDR
    logic        needs_b;     // operacion necesita segundo input (Add)

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st_state <= ST_IDLE;
            st_rd_addr <= 0; st_rd_en <= 0;
            st_wr_addr <= 0; st_wr_data <= 0; st_wr_en <= 0;
            lr_x_in <= 0; lr_vi <= 0;
            add_a_in <= 0; add_b_in <= 0; add_vi <= 0;
            st_idx <= 0; st_total <= 0;
            st_done_r <= 0; captured_a <= 0; needs_b <= 0;
        end else begin
            st_rd_en <= 0;
            st_wr_en <= 0;
            lr_vi <= 0;
            add_vi <= 0;
            st_done_r <= 0;

            case (st_state)

            ST_IDLE: begin
                if (start && cfg_op_type != 4'd0) begin // not Conv
                    st_idx <= 0;
                    st_total <= cfg_c_in * cfg_h_in * cfg_w_in;
                    needs_b <= (cfg_op_type == 4'd2); // Add needs B
                    st_state <= ST_EMIT_A;
                end
            end

            // Leer input A de DDR
            ST_EMIT_A: begin
                if (st_idx < st_total) begin
                    st_rd_addr <= cfg_addr_input + st_idx;
                    st_rd_en <= 1;
                    st_state <= ST_WAIT_A;
                end else begin
                    st_state <= ST_DONE;
                end
            end

            ST_WAIT_A: begin
                // Esperar 1 ciclo para que DDR actualice rd_data
                st_state <= ST_CAPTURE_A;
            end

            ST_CAPTURE_A: begin
                captured_a <= ddr_rd_data;  // AHORA el dato esta disponible
                st_state <= needs_b ? ST_EMIT_B : ST_CAPTURE;
            end

            // Leer input B de DDR (solo Add)
            ST_EMIT_B: begin
                st_rd_addr <= cfg_addr_input_b + st_idx;
                st_rd_en <= 1;
                st_state <= ST_WAIT_B;
            end

            ST_WAIT_B: begin
                st_state <= ST_CAPTURE_B;
            end

            ST_CAPTURE_B: begin
                // dato B disponible en ddr_rd_data
                st_state <= ST_CAPTURE;
            end

            // Alimentar módulo con datos capturados
            ST_CAPTURE: begin
                case (cfg_op_type)
                    4'd1: begin // LeakyRelu
                        lr_x_in <= captured_a;
                        lr_vi <= 1;
                    end
                    4'd2: begin // Add
                        add_a_in <= captured_a;
                        add_b_in <= ddr_rd_data;
                        add_vi <= 1;
                    end
                endcase
                st_state <= ST_PROCESS;
            end

            // Esperar resultado del modulo (4-5 ciclos de pipeline)
            ST_PROCESS: begin
                // Esperar hasta que el modulo produzca valid_out
                if ((cfg_op_type == 4'd1 && lr_vo) ||
                    (cfg_op_type == 4'd2 && add_vo)) begin
                    st_state <= ST_WRITE;
                end
                // Si no, seguir esperando en ST_PROCESS
            end

            // Escribir resultado en DDR
            ST_WRITE: begin
                st_wr_addr <= cfg_addr_output + st_idx;
                case (cfg_op_type)
                    4'd1: st_wr_data <= lr_y_out;
                    4'd2: st_wr_data <= add_y_out;
                    default: st_wr_data <= captured_a; // passthrough
                endcase
                st_wr_en <= 1;
                st_idx <= st_idx + 1;
                st_state <= ST_EMIT_A;
            end

            ST_DONE: begin
                st_done_r <= 1;
                st_state <= ST_IDLE;
            end

            endcase
        end
    end

    // ── Mux DDR según op_type ──
    logic is_conv;
    assign is_conv = (cfg_op_type == 4'd0);

    assign conv_start = start && is_conv;

    assign ddr_rd_addr = is_conv ? conv_rd_addr : st_rd_addr;
    assign ddr_rd_en   = is_conv ? conv_rd_en   : st_rd_en;
    assign ddr_wr_addr = is_conv ? conv_wr_addr : st_wr_addr;
    assign ddr_wr_data = is_conv ? conv_wr_data : st_wr_data;
    assign ddr_wr_en   = is_conv ? conv_wr_en   : st_wr_en;

    assign done = is_conv ? conv_done : st_done_r;
    assign busy = is_conv ? conv_busy : (st_state != ST_IDLE);

endmodule

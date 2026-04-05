// conv_engine.sv — Motor de convolucion con FSM
//
// DDR tiene latencia 1 ciclo (registrada):
//   Ciclo T:   poner rd_addr, rd_en=1
//   Ciclo T+1: rd_data tiene el dato
//
// Todas las señales son registradas (non-blocking).
// No se mezcla blocking con non-blocking.
// Cada lectura DDR usa 2 estados: EMIT + CAPTURE.

module conv_engine #(
    parameter N_MAC = 32
)(
    input  logic        clk,
    input  logic        rst_n,

    // Configuracion
    input  logic [9:0]  cfg_c_in,
    input  logic [9:0]  cfg_c_out,
    input  logic [9:0]  cfg_h_in,
    input  logic [9:0]  cfg_w_in,
    input  logic [1:0]  cfg_ksize,     // 0=1x1, 2=3x3
    input  logic [0:0]  cfg_stride,
    input  logic [0:0]  cfg_pad,
    input  logic signed [8:0]  cfg_x_zp,
    input  logic signed [7:0]  cfg_w_zp,
    input  logic [31:0] cfg_M0,
    input  logic [5:0]  cfg_n_shift,
    input  logic signed [7:0]  cfg_y_zp,
    input  logic [24:0] cfg_addr_input,
    input  logic [24:0] cfg_addr_weights,
    input  logic [24:0] cfg_addr_bias,
    input  logic [24:0] cfg_addr_output,

    // Control
    input  logic        start,
    output logic        done,
    output logic        busy,

    // DDR (1 ciclo latencia, registrada)
    output logic [24:0] ddr_rd_addr,
    input  logic [7:0]  ddr_rd_data,
    output logic        ddr_rd_en,
    output logic [24:0] ddr_wr_addr,
    output logic [7:0]  ddr_wr_data,
    output logic        ddr_wr_en
);

    // Dimensiones
    logic [9:0] kh_size, kw_size, pad_val, stride_val, h_out, w_out;
    always_comb begin
        kh_size    = (cfg_ksize == 0) ? 10'd1 : 10'd3;
        kw_size    = (cfg_ksize == 0) ? 10'd1 : 10'd3;
        pad_val    = cfg_pad ? 10'd1 : 10'd0;
        stride_val = cfg_stride ? 10'd2 : 10'd1;
        // stride es solo 1 o 2, evitar divisor hardware
        if (cfg_stride)
            h_out = ((cfg_h_in + 2*pad_val - kh_size) >> 1) + 1;
        else
            h_out = cfg_h_in + 2*pad_val - kh_size + 1;
        if (cfg_stride)
            w_out = ((cfg_w_in + 2*pad_val - kw_size) >> 1) + 1;
        else
            w_out = cfg_w_in + 2*pad_val - kw_size + 1;
    end

    // Padding check (combinacional)
    logic signed [10:0] ih_s, iw_s;
    logic in_padding;
    always_comb begin
        ih_s = $signed({1'b0, oh}) * $signed({1'b0, stride_val}) +
               $signed({1'b0, kh}) - $signed({1'b0, pad_val});
        iw_s = $signed({1'b0, ow}) * $signed({1'b0, stride_val}) +
               $signed({1'b0, kw}) - $signed({1'b0, pad_val});
        in_padding = (ih_s < 0) || (ih_s >= $signed({1'b0, cfg_h_in})) ||
                     (iw_s < 0) || (iw_s >= $signed({1'b0, cfg_w_in}));
    end

    // MAC array
    logic signed [8:0]    mac_a;
    logic [N_MAC*8-1:0]   mac_b;
    logic [N_MAC*32-1:0]  mac_bias;
    logic mac_vi, mac_lb, mac_clr;
    logic [N_MAC*32-1:0]  mac_acc;

    mac_array #(.N_MAC(N_MAC)) u_mac (
        .clk(clk), .rst_n(rst_n),
        .a_in(mac_a), .b_packed(mac_b), .bias_packed(mac_bias),
        .valid_in(mac_vi), .load_bias(mac_lb), .clear(mac_clr),
        .acc_packed(mac_acc), .valid_out()
    );

    // Requantizer
    logic signed [31:0] rq_acc_in;
    logic rq_vi;
    logic signed [7:0] rq_out;
    logic rq_vo;

    requantize u_rq (
        .clk(clk), .rst_n(rst_n),
        .acc_in(rq_acc_in), .valid_in(rq_vi),
        .M0(cfg_M0), .n_shift(cfg_n_shift), .y_zp(cfg_y_zp),
        .y_out(rq_out), .valid_out(rq_vo)
    );

    // Buffers
    // Max pesos por tile: N_MAC * MAX_C_IN * 3 * 3
    // Para tiling IC por chunks de 64: 32 * 64 * 3 * 3 = 18,432
    // Para layer_005 sin tiling: 32 * 3 * 3 * 3 = 864
    // TODO: implementar tiling IC para capas grandes
    localparam WB_SIZE = 32768;  // 32K max (cabe en BRAM)
    logic signed [7:0]  weight_buf [0:WB_SIZE-1];
    logic signed [31:0] bias_buf [0:N_MAC-1];
    logic [31:0]        bias_shift_reg;

    // FSM
    typedef enum logic [4:0] {
        IDLE,
        // Pesos: emitir lectura, esperar, capturar
        WL_EMIT,        // emitir read para weight[w_idx]
        WL_WAIT,        // esperar 1 ciclo (DDR latencia)
        WL_CAPTURE,     // capturar rd_data → weight_buf[w_idx]
        // Bias: emitir lectura, esperar, capturar
        BL_EMIT,
        BL_WAIT,
        BL_CAPTURE,
        // Pixel
        INIT_ROW,
        INIT_PIXEL,
        BIAS_LOAD,      // cargar bias en MAC array
        // MAC: emitir lectura, esperar, capturar + fire
        MAC_ADDR_CALC,  // pre-computar direcciones (evitar mult chains)
        MAC_EMIT,       // emitir read de activacion
        MAC_WAIT_DDR,   // esperar 1 ciclo DDR
        MAC_CAPTURE,    // capturar rd_data → mac_a
        MAC_FIRE,       // pulsar mac_vi=1
        MAC_DONE_WAIT,  // esperar etapa 1 del MAC pipeline
        MAC_DONE_WAIT2, // esperar etapa 2 del MAC pipeline
        // Requant + write
        RQ_EMIT,        // alimentar rq_acc_in
        RQ_CAPTURE,     // esperar rq_vo, escribir en DDR
        // Next
        NEXT_PIXEL,
        DONE_ST
    } state_t;

    state_t state;
    logic [19:0] w_idx, w_total;  // max: 32*1024*3*3 = 294,912 (18 bits)
    logic [9:0] bias_word_idx;
    logic [1:0] bias_byte_idx;
    logic [9:0] oh, ow, kh, kw, ic;
    logic [9:0] rq_ch;
    logic       pad_saved;
    logic [24:0] act_addr_r;    // direccion de activacion pre-computada
    logic [19:0] w_base_idx_r;  // indice base de peso pre-computado  // padding registrado para este paso MAC

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            done <= 0; busy <= 0;
            ddr_rd_addr <= 0; ddr_rd_en <= 0;
            ddr_wr_addr <= 0; ddr_wr_data <= 0; ddr_wr_en <= 0;
            mac_a <= 0; mac_b <= 0; mac_bias <= 0;
            mac_vi <= 0; mac_lb <= 0; mac_clr <= 0;
            rq_acc_in <= 0; rq_vi <= 0;
            w_idx <= 0; w_total <= 0;
            bias_word_idx <= 0; bias_byte_idx <= 0; bias_shift_reg <= 0;
            oh <= 0; ow <= 0; kh <= 0; kw <= 0; ic <= 0;
            rq_ch <= 0; pad_saved <= 0;
            act_addr_r <= 0; w_base_idx_r <= 0;
        end else begin
            // Defaults
            ddr_rd_en <= 0;
            ddr_wr_en <= 0;
            mac_vi <= 0;
            mac_lb <= 0;
            mac_clr <= 0;
            rq_vi <= 0;
            done <= 0;

            case (state)

            IDLE: begin
                busy <= 0;
                if (start) begin
                    busy <= 1;
                    w_idx <= 0;
                    w_total <= cfg_c_out * cfg_c_in * kh_size * kw_size;
                    state <= WL_EMIT;
                end
            end

            // ── Cargar pesos (3 ciclos por byte: EMIT, WAIT, CAPTURE) ──
            WL_EMIT: begin
                if (w_idx < w_total) begin
                    ddr_rd_addr <= cfg_addr_weights + {15'b0, w_idx};
                    ddr_rd_en <= 1;
                    state <= WL_WAIT;
                end else begin
                    state <= BL_EMIT;
                    bias_word_idx <= 0;
                    bias_byte_idx <= 0;
                    bias_shift_reg <= 0;
                end
            end

            WL_WAIT: begin
                // DDR procesa la lectura en este ciclo
                // rd_data se actualiza con el non-blocking del DDR model
                state <= WL_CAPTURE;
            end

            WL_CAPTURE: begin
                // AHORA rd_data tiene el dato correcto
                weight_buf[w_idx] <= ddr_rd_data;
                w_idx <= w_idx + 1;
                state <= WL_EMIT;
            end

            // ── Cargar bias (3 ciclos por byte: EMIT, WAIT, CAPTURE) ──
            BL_EMIT: begin
                if (bias_word_idx < N_MAC) begin
                    ddr_rd_addr <= cfg_addr_bias +
                                   bias_word_idx * 4 + {23'b0, bias_byte_idx};
                    ddr_rd_en <= 1;
                    state <= BL_WAIT;
                end else begin
                    state <= INIT_ROW;
                    oh <= 0;
                end
            end

            BL_WAIT: begin
                state <= BL_CAPTURE;
            end

            BL_CAPTURE: begin
                // Shift register: byte entra por arriba (little-endian)
                bias_shift_reg <= {ddr_rd_data, bias_shift_reg[31:8]};

                if (bias_byte_idx == 2'd3) begin
                    bias_buf[bias_word_idx] <= {ddr_rd_data, bias_shift_reg[31:8]};
                    bias_byte_idx <= 0;
                    bias_word_idx <= bias_word_idx + 1;
                end else begin
                    bias_byte_idx <= bias_byte_idx + 1;
                end
                state <= BL_EMIT;
            end

            // ── Procesar filas ──
            INIT_ROW: begin
                ow <= 0;
                state <= INIT_PIXEL;
            end

            INIT_PIXEL: begin
                mac_clr <= 1;
                kh <= 0; kw <= 0; ic <= 0;
                // Preparar bias empaquetado
                for (int i = 0; i < N_MAC; i++)
                    mac_bias[i*32 +: 32] <= bias_buf[i];
                state <= BIAS_LOAD;
            end

            BIAS_LOAD: begin
                mac_lb <= 1;
                state <= MAC_ADDR_CALC;
            end

            // ── MAC: pre-computar direcciones en MAC_ADDR_CALC ──
            // Evitar cadenas de multiplicacion en 1 ciclo.
            // Calcular la direccion de activacion y el indice de peso
            // en un ciclo separado, luego emitir la lectura DDR.
            MAC_ADDR_CALC: begin
                pad_saved <= in_padding;

                if (!in_padding) begin
                    // Direccion de activacion: pre-computar con sumas
                    // addr = base + ic * H*W + ih * W + iw
                    // TODO: reemplazar multiplicaciones con contadores
                    // incrementales cuando se optimice para timing
                    act_addr_r <= cfg_addr_input +
                                  ic * cfg_h_in * cfg_w_in +
                                  ih_s[9:0] * cfg_w_in + iw_s[9:0];
                end

                // Indice de peso: pre-computar
                // TODO: reemplazar con contador incremental
                w_base_idx_r <= ic * kh_size * kw_size +
                                kh * kw_size + kw;

                state <= MAC_EMIT;
            end

            MAC_EMIT: begin
                if (!pad_saved) begin
                    ddr_rd_addr <= act_addr_r;
                    ddr_rd_en <= 1;
                end

                // Cargar pesos del weight_buf usando indice pre-computado
                // El stride por filtro (cfg_c_in * kh_size * kw_size) es
                // constante por capa. TODO: pre-computar como registro.
                begin
                    integer mm;
                    logic [19:0] w_stride_per_filter;
                    w_stride_per_filter = cfg_c_in * kh_size * kw_size;
                    for (mm = 0; mm < N_MAC; mm = mm + 1)
                        mac_b[mm*8 +: 8] <= weight_buf[
                            mm * w_stride_per_filter + w_base_idx_r];
                end

                state <= MAC_WAIT_DDR;
            end

            MAC_WAIT_DDR: begin
                // Esperar 1 ciclo para que DDR actualice rd_data
                state <= MAC_CAPTURE;
            end

            MAC_CAPTURE: begin
                // AHORA rd_data tiene el dato correcto
                if (pad_saved)
                    mac_a <= 9'sd0;
                else
                    mac_a <= $signed({1'b0, ddr_rd_data}) - cfg_x_zp;

                state <= MAC_FIRE;
            end

            MAC_FIRE: begin
                mac_vi <= 1;

                // Avanzar contadores
                if (ic < cfg_c_in - 1) begin
                    ic <= ic + 1;
                    state <= MAC_ADDR_CALC;
                end else if (kw < kw_size - 1) begin
                    ic <= 0; kw <= kw + 1;
                    state <= MAC_ADDR_CALC;
                end else if (kh < kh_size - 1) begin
                    ic <= 0; kw <= 0; kh <= kh + 1;
                    state <= MAC_ADDR_CALC;
                end else begin
                    // Todos los MACs hechos
                    // Esperar 1 ciclo para que mac_acc se actualice
                    // (el ultimo mac_vi=1 necesita 1 ciclo para resolverse)
                    state <= MAC_DONE_WAIT;
                    rq_ch <= 0;
                end
            end

            MAC_DONE_WAIT: begin
                // Esperar 1 ciclo mas para que el pipeline de 2 etapas
                // del MAC array termine de acumular el ultimo producto
                state <= MAC_DONE_WAIT2;
            end

            MAC_DONE_WAIT2: begin
                // mac_acc ya tiene los valores finales
                state <= RQ_EMIT;
            end

            // ── Requantizar canal por canal ──
            RQ_EMIT: begin
                if (rq_ch < N_MAC) begin
                    rq_acc_in <= $signed(mac_acc[rq_ch * 32 +: 32]);
                    rq_vi <= 1;
                    rq_ch <= rq_ch + 1;
                    state <= RQ_CAPTURE;
                end else begin
                    state <= NEXT_PIXEL;
                end
            end

            RQ_CAPTURE: begin
                if (rq_vo) begin
                    // Escribir resultado en DDR
                    // TODO: TIMING — 2 multiplicaciones en 1 ciclo
                    // Reemplazar con contador incremental de direccion
                    ddr_wr_addr <= cfg_addr_output +
                                   (rq_ch - 1) * h_out * w_out +
                                   oh * w_out + ow;
                    ddr_wr_data <= rq_out;
                    ddr_wr_en <= 1;
                    state <= RQ_EMIT;
                end
            end

            // ── Siguiente pixel ──
            NEXT_PIXEL: begin
                if (ow < w_out - 1) begin
                    ow <= ow + 1;
                    state <= INIT_PIXEL;
                end else if (oh < h_out - 1) begin
                    oh <= oh + 1;
                    state <= INIT_ROW;
                end else begin
                    state <= DONE_ST;
                end
            end

            DONE_ST: begin
                done <= 1;
                busy <= 0;
                state <= IDLE;
            end

            endcase
        end
    end

endmodule

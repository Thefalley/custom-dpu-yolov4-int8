// ddr_model.sv — Modelo de DDR para simulacion
//
// Simula la DDR como un array grande de bytes.
// El FPGA lee y escribe a traves de interfaces simples
// (sin protocolo AXI completo, eso viene despues).
//
// Interfaz:
//   write_byte(addr, data) — escribe 1 byte
//   read_byte(addr) → data — lee 1 byte
//   burst_write(addr, data[], len) — escribe bloque
//   burst_read(addr, len) → data[] — lee bloque
//
// En hardware real esto seria AXI HP. Aqui es acceso directo
// para verificar que el flujo de datos es correcto.

module ddr_model #(
    parameter DDR_SIZE = 32*1024*1024  // 32 MB (suficiente para test)
)(
    input  logic        clk,
    input  logic        rst_n,

    // Puerto de escritura
    input  logic [24:0] wr_addr,
    input  logic [7:0]  wr_data,
    input  logic        wr_en,

    // Puerto de lectura
    input  logic [24:0] rd_addr,
    output logic [7:0]  rd_data,
    input  logic        rd_en,

    // Contadores de acceso (para verificar trafico)
    output logic [31:0] total_bytes_read,
    output logic [31:0] total_bytes_written
);

    // DDR storage
    logic [7:0] mem [0:DDR_SIZE-1];

    // Todo registrado. Latencia de lectura: 1 ciclo.
    // Ciclo T: poner rd_addr + rd_en=1
    // Ciclo T+1: rd_data tiene el dato
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            total_bytes_read    <= 0;
            total_bytes_written <= 0;
            rd_data             <= 0;
        end else begin
            if (wr_en) begin
                mem[wr_addr] <= wr_data;
                total_bytes_written <= total_bytes_written + 1;
            end
            if (rd_en) begin
                rd_data <= mem[rd_addr];
                total_bytes_read <= total_bytes_read + 1;
            end
        end
    end

    // Tarea para carga inicial desde testbench (no sintetizable)
    task load_block(input [24:0] base_addr, input [7:0] data[], input int len);
        for (int i = 0; i < len; i++)
            mem[base_addr + i] = data[i];
    endtask

    task read_block(input [24:0] base_addr, output [7:0] data[], input int len);
        for (int i = 0; i < len; i++)
            data[i] = mem[base_addr + i];
    endtask

endmodule

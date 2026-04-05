/*
 * sal_stub.h — Stubs para SAL annotations de Windows SDK
 * Son solo hints para el analizador estatico de MSVC; en MinGW/GCC
 * no existen y hay que definirlos como macros vacias.
 */
#ifndef SAL_STUB_H
#define SAL_STUB_H

/* anotaciones basicas */
#define _In_
#define _In_z_
#define _In_opt_
#define _In_opt_z_
#define _Out_
#define _Outptr_
#define _Outptr_opt_
#define _Out_opt_
#define _Inout_
#define _Inout_opt_
#define _Ret_maybenull_
#define _Ret_notnull_
#define _Check_return_
#define _Null_terminated_
#define _Frees_ptr_opt_
#define _Frees_ptr_

/* anotaciones con parametro de tamanio */
#define _In_reads_(x)
#define _In_reads_z_(x)
#define _In_reads_or_z_(x)
#define _In_reads_bytes_(x)
#define _In_reads_opt_(x)
#define _Out_writes_(x)
#define _Out_writes_opt_(x)
#define _Out_writes_bytes_(x)
#define _Out_writes_bytes_opt_(x)
#define _Out_writes_bytes_all_(x)
#define _Out_writes_all_(x)
#define _Inout_updates_(x)
#define _Inout_updates_all_(x)
#define _Inout_updates_bytes_(x)
#define _Inout_updates_bytes_all_(x)
#define _Outptr_result_buffer_(x)
#define _Outptr_result_bytebuffer_(x)
#define _Outptr_result_buffer_maybenull_(x)
#define _Outptr_result_bytebuffer_maybenull_(x)
#define _Outptr_result_nullonfailure_
#define _Outptr_result_maybenull_
#define _Outptr_result_z_

/* anotaciones de campos de struct */
#define _Field_size_(x)
#define _Field_size_opt_(x)
#define _Field_size_bytes_(x)
#define _Field_z_

/* anotaciones de retorno */
#define _Return_type_success_(x)
#define _Must_inspect_result_
#define _Success_(x)
#define _When_(x, y)

#endif /* SAL_STUB_H */

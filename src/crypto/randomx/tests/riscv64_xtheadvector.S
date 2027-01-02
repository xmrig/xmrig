/* RISC-V - test if the assembler supports the XTheadVector extension (RVV 0.7.1) */

.option arch, rv64gc_xtheadvector

.text
.global main

main:
    th.vsetvli x0, x0, e8, m1
    li x10, 0
    ret

#if defined(__ELF__)
.section .note.GNU-stack,"",%progbits
#endif

/* RISC-V - test if the T-Head (XuanTie C9xx) vendor extensions are present and behave as expected */

.text
.global main

main:
    li x10, 1
    li x5, 3
    li x6, 5
    th.addsl x7, x5, x6, 2      /* 3 + (5 << 2) = 23 */
    li x28, 23
    bne x7, x28, fail
    th.srri x7, x6, 1           /* 5 ror 1 = (1 << 63) | 2 */
    li x28, 0x8000000000000002
    bne x7, x28, fail
    li x6, 0x1234
    th.extu x7, x6, 11, 4       /* 0x23 */
    li x28, 0x23
    bne x7, x28, fail
    addi sp, sp, -16
    sd x5, 0(sp)
    sd x6, 8(sp)
    th.ldd x7, x28, (sp), 0, 4
    li x29, 1
    th.lrd x30, sp, x29, 3
    addi sp, sp, 16
    bne x7, x5, fail
    bne x28, x6, fail
    bne x30, x6, fail
    th.tst x7, x5, 1            /* bit 1 of 3 = 1 */
    bne x7, x29, fail
    li x7, 7
    th.mveqz x7, x5, x0         /* 3 */
    bne x7, x5, fail
    th.mula x7, x5, x5          /* 3 + 3 * 3 = 12 */
    li x28, 12
    bne x7, x28, fail
    li x10, 0
fail:
    ret

#if defined(__ELF__)
.section .note.GNU-stack,"",%progbits
#endif

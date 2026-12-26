# Copyright (c) 2018-2019, tevador <tevador@gmail.com>
# Copyright (c) 2019, SChernykh    <https://github.com/SChernykh>
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# 	* Redistributions of source code must retain the above copyright
# 	  notice, this list of conditions and the following disclaimer.
# 	* Redistributions in binary form must reproduce the above copyright
# 	  notice, this list of conditions and the following disclaimer in the
# 	  documentation and/or other materials provided with the distribution.
# 	* Neither the name of the copyright holder nor the
# 	  names of its contributors may be used to endorse or promote products
# 	  derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#if defined(__APPLE__)
#define DECL(x) _##x
#else
#define DECL(x) x
#endif

#ifdef XMRIG_ARM64_RX_PAIR
#include "jit_compiler_a64_static.hpp"
#endif

	.arch armv8-a+crypto
#if defined(__ELF__)
	.section .rodata
#else
	.text
#endif
	.global DECL(randomx_program_aarch64)
	.global DECL(randomx_program_aarch64_main_loop)
	.global DECL(randomx_program_aarch64_vm_instructions)
	.global DECL(randomx_program_aarch64_imul_rcp_literals_end)
	.global DECL(randomx_program_aarch64_vm_instructions_end)
	.global DECL(randomx_program_aarch64_cacheline_align_mask1)
	.global DECL(randomx_program_aarch64_cacheline_align_mask2)
	.global DECL(randomx_program_aarch64_update_spMix1)
	.global DECL(randomx_program_aarch64_v2_FE_mix)
	.global DECL(randomx_program_aarch64_v1_FE_mix)
	.global DECL(randomx_program_aarch64_v2_FE_mix_soft_aes)
#if defined(__ELF__)
	.hidden DECL(randomx_program_aarch64_aes_lut_pointers)
#endif
	.global DECL(randomx_program_aarch64_aes_lut_pointers)
	.global DECL(randomx_program_aarch64_vm_instructions_end_light)
	.global DECL(randomx_program_aarch64_vm_instructions_end_light_tweak)
	.global DECL(randomx_program_aarch64_light_cacheline_align_mask)
	.global DECL(randomx_program_aarch64_light_dataset_offset)
	.global DECL(randomx_program_aarch64_vm_instructions_end_v1)
	.global DECL(randomx_program_aarch64_vm_instructions_end_v2)
	.global DECL(randomx_program_aarch64_vm_instructions_end_light_v1)
	.global DECL(randomx_program_aarch64_vm_instructions_end_light_v2)
	.global DECL(randomx_init_dataset_aarch64)
	.global DECL(randomx_init_dataset_aarch64_end)
	.global DECL(randomx_calc_dataset_item_aarch64)
	.global DECL(randomx_calc_dataset_item_aarch64_prefetch)
	.global DECL(randomx_calc_dataset_item_aarch64_mix)
	.global DECL(randomx_calc_dataset_item_aarch64_store_result)
	.global DECL(randomx_calc_dataset_item_aarch64_end)
	.global DECL(randomx_init_dataset_aarch64_pair)
	.global DECL(randomx_init_dataset_aarch64_pair_tail_call)
	.global DECL(randomx_calc_dataset_pair_aarch64_mix)
	.global DECL(randomx_calc_dataset_pair_aarch64_store)
	.global DECL(randomx_calc_dataset_pair_aarch64_end)

# Register allocation

# x0  -> pointer to reg buffer and then literal for IMUL_RCP
# x1  -> pointer to mem buffer and then to dataset
# x2  -> pointer to scratchpad
# x3  -> loop counter or current PairState
# x4  -> "r0"
# x5  -> "r1"
# x6  -> "r2"
# x7  -> "r3"
# x8  -> fpcr (reversed bits)
# x9  -> mx, ma
# x10 -> spMix1, then the second IMUL_RCP literal in paired mode
# x11 -> literal for IMUL_RCP
# x12 -> "r4"
# x13 -> "r5"
# x14 -> "r6"
# x15 -> "r7"
# x16 -> spAddr0
# x17 -> spAddr1
# x18 -> unused (platform register, don't touch it)
# x19 -> temporary
# x20 -> temporary
# x21 -> literal for IMUL_RCP
# x22 -> literal for IMUL_RCP
# x23 -> literal for IMUL_RCP
# x24 -> literal for IMUL_RCP
# x25 -> literal for IMUL_RCP
# x26 -> literal for IMUL_RCP
# x27 -> literal for IMUL_RCP
# x28 -> literal for IMUL_RCP
# x29 -> literal for IMUL_RCP or frame pointer in paired mode
# x30 -> literal for IMUL_RCP

# v0-v15 -> store 32-bit literals
# v16 -> "f0"
# v17 -> "f1"
# v18 -> "f2"
# v19 -> "f3"
# v20 -> "e0"
# v21 -> "e1"
# v22 -> "e2"
# v23 -> "e3"
# v24 -> "a0"
# v25 -> "a1"
# v26 -> "a2"
# v27 -> "a3"
# v28 -> temporary
# v29 -> E 'and' mask = 0x00ffffffffc0000000ffffffffc00000
# v30 -> E 'or' mask  = 0x3*00000000******3*00000000******
# v31 -> scale mask   = 0x80f000000000000080f0000000000000

	.balign 4
DECL(randomx_program_aarch64):
	# Save callee-saved registers
	sub	sp, sp, 192
	stp	x16, x17, [sp]
	str	x19, [sp, 16]
	stp	x20, x21, [sp, 32]
	stp	x22, x23, [sp, 48]
	stp	x24, x25, [sp, 64]
	stp	x26, x27, [sp, 80]
	stp	x28, x29, [sp, 96]
	stp	x8, x30, [sp, 112]
	stp	d8, d9, [sp, 128]
	stp	d10, d11, [sp, 144]
	stp	d12, d13, [sp, 160]
	stp	d14, d15, [sp, 176]

	# Zero integer registers
	mov	x4, xzr
	mov	x5, xzr
	mov	x6, xzr
	mov	x7, xzr
	mov	x12, xzr
	mov	x13, xzr
	mov	x14, xzr
	mov	x15, xzr

	# Load ma, mx and dataset pointer
	ldp	x9, x1, [x1]

	# Load initial spMix value
	mov	x10, x9

	# Load group A registers
	ldp	q24, q25, [x0, 192]
	ldp	q26, q27, [x0, 224]

	# Load E 'and' mask
	mov	x16, 0x00FFFFFFFFC00000
	ins	v29.d[0], x16
	ins	v29.d[1], x16

	# Load E 'or' mask (stored in reg.f[0])
	ldr	q30, [x0, 64]

	# Load scale mask
	mov	x16, 0x80f0000000000000
	dup	v31.2d, x16

	# Read fpcr
	mrs	x8, fpcr
	rbit	x8, x8

	# Save x0 and reserve stack space for light mode
	str	x0, [sp, -112]!

	# Read literals
	adr	x30, literal_v0
	ldp	q0, q1, [x30]
	ldp	q2, q3, [x30, 32]
	ldp	q4, q5, [x30, 64]
	ldp	q6, q7, [x30, 96]
	ldp	q8, q9, [x30, 128]
	ldp	q10, q11, [x30, 160]
	ldp	q12, q13, [x30, 192]
	ldp	q14, q15, [x30, 224]

	ldp	x0, x11, [x30, -96]	// literal_x0
	ldp	x21, x22, [x30, -80]	// literal_x21
	ldp	x23, x24, [x30, -64]	// literal_x23
	ldp	x25, x26, [x30, -48]	// literal_x25
	ldp	x27, x28, [x30, -32]	// literal_x27
	ldp	x29, x30, [x30, -16]	// literal_x29

	# Jump over the padding bytes
	b DECL(randomx_program_aarch64_main_loop)

	.balign 64
DECL(randomx_program_aarch64_main_loop):
	# spAddr0 = spMix1 & ScratchpadL3Mask64;
	# spAddr1 = (spMix1 >> 32) & ScratchpadL3Mask64;
	lsr	x20, x10, 32

	# Actual mask will be inserted by JIT compiler
	and	w16, w10, 1
	and	w17, w20, 1

	# x16 = scratchpad + spAddr0
	# x17 = scratchpad + spAddr1
	add	x16, x16, x2
	add	x17, x17, x2

#ifdef XMRIG_ARM64_RX_PAIR
L_pair_loads:
#endif
	# xor integer registers with scratchpad data (spAddr0)
	ldp	x20, x19, [x16]
	eor	x4, x4, x20
	eor	x5, x5, x19
	ldp	x20, x19, [x16, 16]
	eor	x6, x6, x20
	eor	x7, x7, x19
	ldp	x20, x19, [x16, 32]
	eor	x12, x12, x20
	eor	x13, x13, x19
	ldp	x20, x19, [x16, 48]
	eor	x14, x14, x20
	eor	x15, x15, x19

	# Load group F/E registers (spAddr1)
	ldp	q17, q19, [x17]
	ldp	q21, q23, [x17, 32]

	sxtl	v16.2d, v17.2s
	sxtl2	v17.2d, v17.4s
	sxtl	v18.2d, v19.2s
	sxtl2	v19.2d, v19.4s

	scvtf	v16.2d, v16.2d
	scvtf	v17.2d, v17.2d
	scvtf	v18.2d, v18.2d
	scvtf	v19.2d, v19.2d

	sxtl	v20.2d, v21.2s
	sxtl2	v21.2d, v21.4s
	sxtl	v22.2d, v23.2s
	sxtl2	v23.2d, v23.4s

	scvtf	v20.2d, v20.2d
	scvtf	v21.2d, v21.2d
	scvtf	v22.2d, v22.2d
	scvtf	v23.2d, v23.2d

	bif	v20.16b, v30.16b, v29.16b
	bif	v21.16b, v30.16b, v29.16b
	bif	v22.16b, v30.16b, v29.16b
	bif	v23.16b, v30.16b, v29.16b

	# Execute VM instructions
DECL(randomx_program_aarch64_vm_instructions):

	# 24 KB buffer for generated instructions
	.fill 6144,4,0

literal_x0:  .fill 1,8,0
literal_x11: .fill 1,8,0
literal_x21: .fill 1,8,0
literal_x22: .fill 1,8,0
literal_x23: .fill 1,8,0
literal_x24: .fill 1,8,0
literal_x25: .fill 1,8,0
literal_x26: .fill 1,8,0
literal_x27: .fill 1,8,0
literal_x28: .fill 1,8,0
literal_x29: .fill 1,8,0
literal_x30: .fill 1,8,0
DECL(randomx_program_aarch64_imul_rcp_literals_end):

literal_v0:  .fill 2,8,0
literal_v1:  .fill 2,8,0
literal_v2:  .fill 2,8,0
literal_v3:  .fill 2,8,0
literal_v4:  .fill 2,8,0
literal_v5:  .fill 2,8,0
literal_v6:  .fill 2,8,0
literal_v7:  .fill 2,8,0
literal_v8:  .fill 2,8,0
literal_v9:  .fill 2,8,0
literal_v10: .fill 2,8,0
literal_v11: .fill 2,8,0
literal_v12: .fill 2,8,0
literal_v13: .fill 2,8,0
literal_v14: .fill 2,8,0
literal_v15: .fill 2,8,0

	.balign 64
DECL(randomx_program_aarch64_vm_instructions_end):
	# Calculate dataset pointer for dataset read
	# Do it here to break false dependency from readReg2 and readReg3 (see next line)
	lsr	x10, x9, 32

	# mx ^= r[readReg2] ^ r[readReg3];
	eor	x9, x9, x20

	# Calculate dataset pointer for dataset prefetch
	mov	w20, w9

	# mx <-> ma
	ror	x9, x9, 32

DECL(randomx_program_aarch64_cacheline_align_mask1):
	# Actual mask will be inserted by JIT compiler
	and	x20, x20, 1
	add	x20, x20, x1

	# Prefetch dataset data
	prfm	pldl1strm, [x20]

DECL(randomx_program_aarch64_cacheline_align_mask2):
	# Actual mask will be inserted by JIT compiler
	and	x10, x10, 1
	add	x10, x10, x1

DECL(randomx_program_aarch64_xor_with_dataset_line):
	# xor integer registers with dataset data
	ldnp	x20, x19, [x10]
	eor	x4, x4, x20
	eor	x5, x5, x19
	ldnp	x20, x19, [x10, 16]
	eor	x6, x6, x20
	eor	x7, x7, x19
	ldnp	x20, x19, [x10, 32]
	eor	x12, x12, x20
	eor	x13, x13, x19
	ldnp	x20, x19, [x10, 48]
	eor	x14, x14, x20
	eor	x15, x15, x19

DECL(randomx_program_aarch64_update_spMix1):
	# JIT compiler will replace it with "eor x10, config.readReg0, config.readReg1"
	eor	x10, x0, x0

	# Store integer registers to scratchpad (spAddr1)
	stp	x4, x5, [x17, 0]
	stp	x6, x7, [x17, 16]
	stp	x12, x13, [x17, 32]
	stp	x14, x15, [x17, 48]

	# RandomX v2 AES tweak (mix group F and group E registers using AES)
DECL(randomx_program_aarch64_v2_FE_mix):

	# Jump to v1 FE mix code if we're running RandomX v1
	# JIT compiler will write a "movi v28.4s, 0" (set v28 to all 0) here if we're running RandomX v2
	# Or, JIT compiler will write a "b randomx_program_aarch64_v2_FE_mix_soft_aes" if we're running RandomX v2 with soft AES
	b DECL(randomx_program_aarch64_v1_FE_mix)

	# f0 = aesenc(f0, e0), f1 = aesdec(f1, e0), f2 = aesenc(f2, e0), f3 = aesdec(f3, e0)

	# Quote from ARM optimization guides for basically all ARM Cortex CPUs starting from Cortex-A53:
	#
	# "pairs of dependent AESE/AESMC and AESD/AESIMC instructions are higher performance
	# when they are adjacent in the program code and both instructions use the same
	# destination register since they are fused"
	#
	# Same applies to all Apple silicon CPUs

	aese	v16.16b, v28.16b
	aesmc	v16.16b, v16.16b
	aesd	v17.16b, v28.16b
	aesimc	v17.16b, v17.16b
	aese	v18.16b, v28.16b
	aesmc	v18.16b, v18.16b
	aesd	v19.16b, v28.16b
	aesimc	v19.16b, v19.16b

	eor	v16.16b, v16.16b, v20.16b
	eor	v17.16b, v17.16b, v20.16b
	eor	v18.16b, v18.16b, v20.16b
	eor	v19.16b, v19.16b, v20.16b

	# f0 = aesenc(f0, e1), f1 = aesdec(f1, e1), f2 = aesenc(f2, e1), f3 = aesdec(f3, e1)

	aese	v16.16b, v28.16b
	aesmc	v16.16b, v16.16b
	aesd	v17.16b, v28.16b
	aesimc	v17.16b, v17.16b
	aese	v18.16b, v28.16b
	aesmc	v18.16b, v18.16b
	aesd	v19.16b, v28.16b
	aesimc	v19.16b, v19.16b

	eor	v16.16b, v16.16b, v21.16b
	eor	v17.16b, v17.16b, v21.16b
	eor	v18.16b, v18.16b, v21.16b
	eor	v19.16b, v19.16b, v21.16b

	# f0 = aesenc(f0, e2), f1 = aesdec(f1, e2), f2 = aesenc(f2, e2), f3 = aesdec(f3, e2)

	aese	v16.16b, v28.16b
	aesmc	v16.16b, v16.16b
	aesd	v17.16b, v28.16b
	aesimc	v17.16b, v17.16b
	aese	v18.16b, v28.16b
	aesmc	v18.16b, v18.16b
	aesd	v19.16b, v28.16b
	aesimc	v19.16b, v19.16b

	eor	v16.16b, v16.16b, v22.16b
	eor	v17.16b, v17.16b, v22.16b
	eor	v18.16b, v18.16b, v22.16b
	eor	v19.16b, v19.16b, v22.16b

	# f0 = aesenc(f0, e3), f1 = aesdec(f1, e3), f2 = aesenc(f2, e3), f3 = aesdec(f3, e3)

	aese	v16.16b, v28.16b
	aesmc	v16.16b, v16.16b
	aesd	v17.16b, v28.16b
	aesimc	v17.16b, v17.16b
	aese	v18.16b, v28.16b
	aesmc	v18.16b, v18.16b
	aesd	v19.16b, v28.16b
	aesimc	v19.16b, v19.16b

	eor	v16.16b, v16.16b, v23.16b
	eor	v17.16b, v17.16b, v23.16b
	eor	v18.16b, v18.16b, v23.16b
	eor	v19.16b, v19.16b, v23.16b

	# Skip v1 FE mix code because we already did v2 FE mix
	b randomx_program_aarch64_FE_store

DECL(randomx_program_aarch64_v1_FE_mix):
	eor	v16.16b, v16.16b, v20.16b
	eor	v17.16b, v17.16b, v21.16b
	eor	v18.16b, v18.16b, v22.16b
	eor	v19.16b, v19.16b, v23.16b

randomx_program_aarch64_FE_store:

	# Store FP registers to scratchpad (spAddr0)
	stp	q16, q17, [x16, 0]
	stp	q18, q19, [x16, 32]

	subs	x3, x3, 1
	bne	DECL(randomx_program_aarch64_main_loop)
	
	# Restore x0
	ldr	x0, [sp], 112

	# Store integer registers
	stp	x4, x5, [x0, 0]
	stp	x6, x7, [x0, 16]
	stp	x12, x13, [x0, 32]
	stp	x14, x15, [x0, 48]

	# Store FP registers
	stp	q16, q17, [x0, 64]
	stp	q18, q19, [x0, 96]
	stp	q20, q21, [x0, 128]
	stp	q22, q23, [x0, 160]

	# Restore callee-saved registers
	ldp	x16, x17, [sp]
	ldr	x19, [sp, 16]
	ldp	x20, x21, [sp, 32]
	ldp	x22, x23, [sp, 48]
	ldp	x24, x25, [sp, 64]
	ldp	x26, x27, [sp, 80]
	ldp	x28, x29, [sp, 96]
	ldp	x8, x30, [sp, 112]
	ldp	d8, d9, [sp, 128]
	ldp	d10, d11, [sp, 144]
	ldp	d12, d13, [sp, 160]
	ldp	d14, d15, [sp, 176]
	add	sp, sp, 192

	ret

DECL(randomx_program_aarch64_vm_instructions_end_light):
	stp	x0, x1, [sp, 80]
	stp	x2, x30, [sp, 96]

	lsr	x2, x9, 32

DECL(randomx_program_aarch64_light_cacheline_align_mask):
	# Actual mask will be inserted by JIT compiler
	and	w2, w2, 1

DECL(randomx_program_aarch64_vm_instructions_end_light_tweak):
	# mx ^= r[readReg2] ^ r[readReg3];
	eor	x9, x9, x20

	# mx <-> ma
	ror	x9, x9, 32

	# x0 -> pointer to cache memory
	mov	x0, x1

	# x1 -> pointer to output
	add	x1, sp, 16

	# x2 -> item number
	lsr	x2, x2, 6

DECL(randomx_program_aarch64_light_dataset_offset):
	# Apply dataset offset (filled in by JIT compiler)
	add	x2, x2, 0
	add	x2, x2, 0

	bl	DECL(randomx_calc_dataset_item_aarch64)

	add	x10, sp, 16
	ldp	x0, x1, [sp, 80]
	ldp	x2, x30, [sp, 96]

	b	DECL(randomx_program_aarch64_xor_with_dataset_line)

DECL(randomx_program_aarch64_vm_instructions_end_v1):
	lsr	x10, x9, 32
	eor	x9, x9, x20
	mov	w20, w9
	ror	x9, x9, 32

DECL(randomx_program_aarch64_vm_instructions_end_v2):
	lsr	x10, x9, 32
	ror	x9, x9, 32
	eor	x9, x9, x20
	mov	w20, w9

DECL(randomx_program_aarch64_vm_instructions_end_light_v1):
	eor	x9, x9, x20
	ror	x9, x9, 32

DECL(randomx_program_aarch64_vm_instructions_end_light_v2):
	ror	x9, x9, 32
	eor	x9, x9, x20

DECL(randomx_program_aarch64_v2_FE_mix_soft_aes):
	sub	sp, sp, 176

	stp	x0, x1, [sp]
	stp	x2, x3, [sp, 16]
	stp	x4, x5, [sp, 32]
	stp	x6, x7, [sp, 48]
	stp	x8, x9, [sp, 64]
	stp	x10, x11, [sp, 80]
	stp	x12, x13, [sp, 96]
	stp	x14, x15, [sp, 112]
	stp	x16, x30, [sp, 128]
	stp	q0, q1, [sp, 144]

	adr	x19, DECL(randomx_program_aarch64_aes_lut_pointers)
	ldp	x19, x20, [x19]

	# f0 = aesenc(f0, e0), f0 = aesenc(f0, e1), f0 = aesenc(f0, e2), f0 = aesenc(f0, e3)
	mov	v0.16b, v16.16b
	mov	v1.16b, v20.16b
	bl	randomx_soft_aesenc
	mov	v1.16b, v21.16b
	bl	randomx_soft_aesenc
	mov	v1.16b, v22.16b
	bl	randomx_soft_aesenc
	mov	v1.16b, v23.16b
	bl	randomx_soft_aesenc
	mov	v16.16b, v0.16b

	# f1 = aesdec(f1, e0), f1 = aesdec(f1, e1), f1 = aesdec(f1, e2), f1 = aesdec(f1, e3)
	mov	v0.16b, v17.16b
	mov	v1.16b, v20.16b
	bl	randomx_soft_aesdec
	mov	v1.16b, v21.16b
	bl	randomx_soft_aesdec
	mov	v1.16b, v22.16b
	bl	randomx_soft_aesdec
	mov	v1.16b, v23.16b
	bl	randomx_soft_aesdec
	mov	v17.16b, v0.16b

	# f2 = aesenc(f2, e0), f2 = aesenc(f2, e1), f2 = aesenc(f2, e2), f2 = aesenc(f2, e3)
	mov	v0.16b, v18.16b
	mov	v1.16b, v20.16b
	bl	randomx_soft_aesenc
	mov	v1.16b, v21.16b
	bl	randomx_soft_aesenc
	mov	v1.16b, v22.16b
	bl	randomx_soft_aesenc
	mov	v1.16b, v23.16b
	bl	randomx_soft_aesenc
	mov	v18.16b, v0.16b

	# f3 = aesdec(f3, e0), f3 = aesdec(f3, e1), f3 = aesdec(f3, e2), f3 = aesdec(f3, e3)
	mov	v0.16b, v19.16b
	mov	v1.16b, v20.16b
	bl	randomx_soft_aesdec
	mov	v1.16b, v21.16b
	bl	randomx_soft_aesdec
	mov	v1.16b, v22.16b
	bl	randomx_soft_aesdec
	mov	v1.16b, v23.16b
	bl	randomx_soft_aesdec
	mov	v19.16b, v0.16b

	ldp	x0, x1, [sp]
	ldp	x2, x3, [sp, 16]
	ldp	x4, x5, [sp, 32]
	ldp	x6, x7, [sp, 48]
	ldp	x8, x9, [sp, 64]
	ldp	x10, x11, [sp, 80]
	ldp	x12, x13, [sp, 96]
	ldp	x14, x15, [sp, 112]
	ldp	x16, x30, [sp, 128]
	ldp	q0, q1, [sp, 144]

	add	sp, sp, 176

	b randomx_program_aarch64_FE_store
	

randomx_soft_aesenc:
	umov	w4, v0.b[5]
	umov	w1, v0.b[10]
	umov	w12, v0.b[15]
	umov	w9, v0.b[9]
	umov	w2, v0.b[14]
	umov	w11, v0.b[3]
	umov	w5, v0.b[0]
	umov	w16, v0.b[4]
	add	x4, x4, 256
	add	x1, x1, 512
	add	x12, x12, 768
	umov	w3, v0.b[13]
	umov	w8, v0.b[2]
	umov	w7, v0.b[7]
	add	x9, x9, 256
	add	x2, x2, 512
	add	x11, x11, 768
	ldr	w10, [x19, x4, lsl 2]
	ldr	w15, [x19, x5, lsl 2]
	umov	w13, v0.b[8]
	ldr	w14, [x19, x12, lsl 2]
	umov	w6, v0.b[1]
	ldr	w1, [x19, x1, lsl 2]
	eor	w10, w10, w15
	ldr	w2, [x19, x2, lsl 2]
	umov	w5, v0.b[6]
	ldr	w9, [x19, x9, lsl 2]
	umov	w4, v0.b[11]
	ldr	w12, [x19, x16, lsl 2]
	eor	w1, w1, w14
	ldr	w11, [x19, x11, lsl 2]
	eor	w1, w1, w10
	add	x8, x8, 512
	add	x3, x3, 256
	add	x7, x7, 768
	eor	w9, w9, w12
	fmov	s28, w1
	eor	w1, w2, w11
	umov	w10, v0.b[12]
	eor	w1, w1, w9
	ldr	w3, [x19, x3, lsl 2]
	add	x6, x6, 256
	ldr	w9, [x19, x13, lsl 2]
	ins	v28.s[1], w1
	ldr	w2, [x19, x8, lsl 2]
	add	x5, x5, 512
	ldr	w7, [x19, x7, lsl 2]
	add	x4, x4, 768
	eor	w1, w3, w9
	ldr	w3, [x19, x6, lsl 2]
	eor	w2, w2, w7
	ldr	w6, [x19, x10, lsl 2]
	eor	w2, w2, w1
	ldr	w1, [x19, x5, lsl 2]
	ldr	w0, [x19, x4, lsl 2]
	eor	w3, w3, w6
	ins	v28.s[2], w2
	eor	w0, w1, w0
	eor	w0, w0, w3
	ins	v28.s[3], w0
	eor	v0.16b, v1.16b, v28.16b
	ret

randomx_soft_aesdec:
	umov	w1, v0.b[10]
	umov	w3, v0.b[7]
	umov	w12, v0.b[13]
	umov	w2, v0.b[14]
	umov	w9, v0.b[11]
	umov	w11, v0.b[1]
	umov	w4, v0.b[0]
	umov	w16, v0.b[4]
	add	x3, x3, 768
	add	x1, x1, 512
	add	x12, x12, 256
	umov	w8, v0.b[5]
	umov	w6, v0.b[2]
	umov	w7, v0.b[15]
	add	x9, x9, 768
	add	x2, x2, 512
	add	x11, x11, 256
	ldr	w15, [x20, x3, lsl 2]
	ldr	w10, [x20, x4, lsl 2]
	umov	w13, v0.b[8]
	ldr	w14, [x20, x12, lsl 2]
	umov	w5, v0.b[9]
	ldr	w1, [x20, x1, lsl 2]
	umov	w3, v0.b[6]
	ldr	w12, [x20, x9, lsl 2]
	umov	w4, v0.b[3]
	ldr	w9, [x20, x16, lsl 2]
	eor	w1, w1, w15
	ldr	w2, [x20, x2, lsl 2]
	eor	w10, w10, w14
	ldr	w11, [x20, x11, lsl 2]
	eor	w1, w1, w10
	add	x8, x8, 256
	add	x6, x6, 512
	add	x7, x7, 768
	eor	w2, w2, w12
	fmov	s28, w1
	eor	w1, w9, w11
	eor	w1, w2, w1
	umov	w9, v0.b[12]
	ldr	w2, [x20, x13, lsl 2]
	add	x5, x5, 256
	ldr	w8, [x20, x8, lsl 2]
	ins	v28.s[1], w1
	ldr	w6, [x20, x6, lsl 2]
	add	x3, x3, 512
	ldr	w7, [x20, x7, lsl 2]
	add	x4, x4, 768
	eor	w2, w2, w8
	ldr	w1, [x20, x9, lsl 2]
	eor	w6, w6, w7
	ldr	w3, [x20, x3, lsl 2]
	eor	w2, w2, w6
	ldr	w4, [x20, x4, lsl 2]
	ldr	w5, [x20, x5, lsl 2]
	ins	v28.s[2], w2
	eor	w0, w1, w5
	eor	w1, w3, w4
	eor	w0, w0, w1
	ins	v28.s[3], w0
	eor	v0.16b, v1.16b, v28.16b
	ret

DECL(randomx_program_aarch64_aes_lut_pointers):
	.fill 2, 8, 0

#ifdef XMRIG_ARM64_RX_PAIR
	.global DECL(randomx_program_aarch64_pair)
	.global DECL(randomx_program_aarch64_pair_resume)
	.global DECL(randomx_program_aarch64_pair_mix)
	.global DECL(randomx_program_aarch64_pair_mask1)
	.global DECL(randomx_program_aarch64_pair_mask2)

	# Switch programs after each iteration to hide dataset latency.
	.balign 16
DECL(randomx_program_aarch64_pair):
	bti	c
	stp	x29, x30, [sp, -96]!
	mov	x29, sp
	stp	x19, x20, [sp, 16]
	stp	x21, x22, [sp, 32]
	stp	x23, x24, [sp, 48]
	stp	x25, x26, [sp, 64]
	stp	x27, x28, [sp, 80]
	mov	x3, x0
	mov	x16, 0x00FFFFFFFFC00000
	dup	v29.2d, x16
	mov	x16, 0x80f0000000000000
	dup	v31.2d, x16

DECL(randomx_program_aarch64_pair_resume):
	bti	j
	ldr	x8, [x3, RX_PAIR_FPCR]
	ldp	x1, x2, [x3, RX_PAIR_DATASET]
	ldp	x9, x10, [x3, RX_PAIR_MXMA]
	ldp	x4, x5, [x3]
	ldp	x6, x7, [x3, 16]
	ldp	x12, x13, [x3, 32]
	ldp	x14, x15, [x3, 48]
	ldp	q24, q25, [x3, 192]
	ldp	q26, q27, [x3, 224]
	ldr	q30, [x3, 64]
	adr	x30, literal_v0

	ldp	x0, x11, [x30, -96]
	ldp	x21, x22, [x30, -80]
	ldp	x23, x24, [x30, -64]
	ldp	x25, x26, [x30, -48]
	ldp	x27, x28, [x30, -32]

	lsr	x20, x10, 32
DECL(randomx_program_aarch64_pair_mask1):
	and	w16, w10, 1
	and	w17, w20, 1
	add	x16, x16, x2
	add	x17, x17, x2

	# x10 is free once both scratchpad addresses have been calculated.
	ldp	x10, x30, [x30, -16]
	rbit	x20, x8
	msr	fpcr, x20
	b	L_pair_loads

DECL(randomx_program_aarch64_pair_mix):
	eor	v16.16b, v16.16b, v20.16b
	eor	v17.16b, v17.16b, v21.16b
	eor	v18.16b, v18.16b, v22.16b
	eor	v19.16b, v19.16b, v23.16b
	stp	q16, q17, [x16]
	stp	q18, q19, [x16, 32]

	lsr	x20, x10, 32
DECL(randomx_program_aarch64_pair_mask2):
	and	w16, w10, 1
	and	w17, w20, 1
	prfm	pldl1keep, [x2, x16]
	prfm	pldl1keep, [x2, x17]

	ldr	x19, [x3, RX_PAIR_REMAINING]
	stp	x4, x5, [x3, 0]
	stp	x6, x7, [x3, 16]
	stp	x12, x13, [x3, 32]
	stp	x14, x15, [x3, 48]
	stp	x9, x10, [x3, RX_PAIR_MXMA]
	subs	x19, x19, 1
	stp	x8, x19, [x3, RX_PAIR_FPCR]
	beq	L_pair_last

	ldp	x3, x20, [x3, RX_PAIR_OTHER]
	br	x20

L_pair_last:
	# Only the final F and E values are needed outside the loop.
	stp	q16, q17, [x3, 64]
	stp	q18, q19, [x3, 96]
	stp	q20, q21, [x3, 128]
	stp	q22, q23, [x3, 160]
	ldp	x3, x20, [x3, RX_PAIR_OTHER]
	ldr	x19, [x3, RX_PAIR_REMAINING]
	cbz	x19, L_pair_exit
	br	x20

L_pair_exit:
	ldp	x19, x20, [sp, 16]
	ldp	x21, x22, [sp, 32]
	ldp	x23, x24, [sp, 48]
	ldp	x25, x26, [sp, 64]
	ldp	x27, x28, [sp, 80]
	ldp	x29, x30, [sp], 96
	ret
#endif


# Input parameters
#
# x0 -> pointer to cache
# x1 -> pointer to dataset memory at startItem
# x2 -> start item
# x3 -> end item

DECL(randomx_init_dataset_aarch64):
	# Save x20 (used as temporary, but must be saved to not break ABI) and x30 (return address)
	stp	x20, x30, [sp, -16]!

	# Load pointer to cache memory
	ldr	x0, [x0]

DECL(randomx_init_dataset_aarch64_main_loop):
	bl	DECL(randomx_calc_dataset_item_aarch64)
	add	x1, x1, 64
	add	x2, x2, 1
	cmp	x2, x3
	bne	DECL(randomx_init_dataset_aarch64_main_loop)

	# Restore x20 and x30
	ldp	x20, x30, [sp], 16

	ret

DECL(randomx_init_dataset_aarch64_end):

# Input parameters
#
# x0 -> pointer to cache memory
# x1 -> pointer to output
# x2 -> item number
#
# Register allocation
#
# x0-x7 -> output value (calculated dataset item)
# x8 -> pointer to cache memory
# x9 -> pointer to output
# x10 -> registerValue
# x11 -> mixBlock
# x12 -> temporary
# x13 -> temporary

DECL(randomx_calc_dataset_item_aarch64):
	sub	sp, sp, 112
	stp	x0, x1, [sp]
	stp	x2, x3, [sp, 16]
	stp	x4, x5, [sp, 32]
	stp	x6, x7, [sp, 48]
	stp	x8, x9, [sp, 64]
	stp	x10, x11, [sp, 80]
	stp	x12, x13, [sp, 96]

	adr	x7, superscalarMul0
	# superscalarMul0, superscalarAdd1
	ldp	x12, x13, [x7]

	ldp	x8, x9, [sp]
	mov	x10, x2

	# rl[0] = (itemNumber + 1) * superscalarMul0;
	madd	x0, x2, x12, x12

	# rl[1] = rl[0] ^ superscalarAdd1;
	eor	x1, x0, x13

	# rl[2] = rl[0] ^ superscalarAdd2;
	ldp	x12, x13, [x7, 16]
	eor	x2, x0, x12

	# rl[3] = rl[0] ^ superscalarAdd3;
	eor	x3, x0, x13

	# rl[4] = rl[0] ^ superscalarAdd4;
	ldp	x12, x13, [x7, 32]
	eor	x4, x0, x12

	# rl[5] = rl[0] ^ superscalarAdd5;
	eor	x5, x0, x13

	# rl[6] = rl[0] ^ superscalarAdd6;
	ldp	x12, x13, [x7, 48]
	eor	x6, x0, x12

	# rl[7] = rl[0] ^ superscalarAdd7;
	eor	x7, x0, x13

	b	DECL(randomx_calc_dataset_item_aarch64_prefetch)

superscalarMul0: .quad 6364136223846793005
superscalarAdd1: .quad 9298411001130361340
superscalarAdd2: .quad 12065312585734608966
superscalarAdd3: .quad 9306329213124626780
superscalarAdd4: .quad 5281919268842080866
superscalarAdd5: .quad 10536153434571861004
superscalarAdd6: .quad 3398623926847679864
superscalarAdd7: .quad 9549104520008361294

# Prefetch -> SuperScalar hash -> Mix will be repeated N times

DECL(randomx_calc_dataset_item_aarch64_prefetch):
	# Actual mask will be inserted by JIT compiler
	and	x11, x10, 1
	add	x11, x8, x11, lsl 6
	prfm	pldl2strm, [x11]

	# Generated SuperScalar hash program goes here

DECL(randomx_calc_dataset_item_aarch64_mix):
	ldp	x12, x13, [x11]
	eor	x0, x0, x12
	eor	x1, x1, x13
	ldp	x12, x13, [x11, 16]
	eor	x2, x2, x12
	eor	x3, x3, x13
	ldp	x12, x13, [x11, 32]
	eor	x4, x4, x12
	eor	x5, x5, x13
	ldp	x12, x13, [x11, 48]
	eor	x6, x6, x12
	eor	x7, x7, x13

DECL(randomx_calc_dataset_item_aarch64_store_result):
	stp	x0, x1, [x9]
	stp	x2, x3, [x9, 16]
	stp	x4, x5, [x9, 32]
	stp	x6, x7, [x9, 48]

	ldp	x0, x1, [sp]
	ldp	x2, x3, [sp, 16]
	ldp	x4, x5, [sp, 32]
	ldp	x6, x7, [sp, 48]
	ldp	x8, x9, [sp, 64]
	ldp	x10, x11, [sp, 80]
	ldp	x12, x13, [sp, 96]
	add	sp, sp, 112

	ret

DECL(randomx_calc_dataset_item_aarch64_end):

DECL(randomx_init_dataset_aarch64_pair):
	# Save callee-saved registers once for the whole item range.
	stp	x19, x20, [sp, -96]!
	stp	x21, x22, [sp, 16]
	stp	x23, x24, [sp, 32]
	stp	x25, x26, [sp, 48]
	stp	x27, x28, [sp, 64]
	str	x30, [sp, 80]
	ldr	x0, [x0]
	sub	x20, x3, x2
	cmp	x20, 2
	b.lo	randomx_init_dataset_aarch64_pair_tail

randomx_init_dataset_aarch64_pair_loop:
	bl	randomx_calc_dataset_pair_aarch64
	add	x1, x1, 128
	add	x2, x2, 2
	sub	x20, x20, 2
	cmp	x20, 2
	b.hs	randomx_init_dataset_aarch64_pair_loop

randomx_init_dataset_aarch64_pair_tail:
	cbz	x20, randomx_init_dataset_aarch64_pair_done
DECL(randomx_init_dataset_aarch64_pair_tail_call):
	# The JIT redirects this call to the generated single-item routine.
	bl	DECL(randomx_calc_dataset_item_aarch64)

randomx_init_dataset_aarch64_pair_done:
	ldr	x30, [sp, 80]
	ldp	x27, x28, [sp, 64]
	ldp	x25, x26, [sp, 48]
	ldp	x23, x24, [sp, 32]
	ldp	x21, x22, [sp, 16]
	ldp	x19, x20, [sp], 96
	ret

# Two independent dataset items. x18 remains reserved by the platform ABI.
# x8, x9 and x19 keep the caller's arguments while the two items are calculated.
randomx_calc_dataset_pair_aarch64:
	mov	x8, x0
	mov	x9, x1
	mov	x19, x2
	mov	x10, x2
	add	x25, x2, 1
	adr	x11, superscalarPairConstants
	ldp	x12, x13, [x11]
	madd	x0, x10, x12, x12
	madd	x14, x25, x12, x12
	eor	x1, x0, x13
	eor	x15, x14, x13
	ldp	x12, x13, [x11, 16]
	eor	x2, x0, x12
	eor	x16, x14, x12
	eor	x3, x0, x13
	eor	x17, x14, x13
	ldp	x12, x13, [x11, 32]
	eor	x4, x0, x12
	eor	x21, x14, x12
	eor	x5, x0, x13
	eor	x22, x14, x13
	ldp	x12, x13, [x11, 48]
	eor	x6, x0, x12
	eor	x23, x14, x12
	eor	x7, x0, x13
	eor	x24, x14, x13
	b	DECL(randomx_calc_dataset_pair_aarch64_mix)

superscalarPairConstants:
	.quad 6364136223846793005
	.quad 9298411001130361340
	.quad 12065312585734608966
	.quad 9306329213124626780
	.quad 5281919268842080866
	.quad 10536153434571861004
	.quad 3398623926847679864
	.quad 9549104520008361294

DECL(randomx_calc_dataset_pair_aarch64_mix):
	ldp	x12, x13, [x11]
	ldp	x27, x28, [x26]
	eor	x0, x0, x12
	eor	x14, x14, x27
	eor	x1, x1, x13
	eor	x15, x15, x28
	ldp	x12, x13, [x11, 16]
	ldp	x27, x28, [x26, 16]
	eor	x2, x2, x12
	eor	x16, x16, x27
	eor	x3, x3, x13
	eor	x17, x17, x28
	ldp	x12, x13, [x11, 32]
	ldp	x27, x28, [x26, 32]
	eor	x4, x4, x12
	eor	x21, x21, x27
	eor	x5, x5, x13
	eor	x22, x22, x28
	ldp	x12, x13, [x11, 48]
	ldp	x27, x28, [x26, 48]
	eor	x6, x6, x12
	eor	x23, x23, x27
	eor	x7, x7, x13
	eor	x24, x24, x28

DECL(randomx_calc_dataset_pair_aarch64_store):
	stp	x0, x1, [x9]
	stp	x14, x15, [x9, 64]
	stp	x2, x3, [x9, 16]
	stp	x16, x17, [x9, 80]
	stp	x4, x5, [x9, 32]
	stp	x21, x22, [x9, 96]
	stp	x6, x7, [x9, 48]
	stp	x23, x24, [x9, 112]
	mov	x0, x8
	mov	x1, x9
	mov	x2, x19
	ret

DECL(randomx_calc_dataset_pair_aarch64_end):

#if defined(__ELF__)
.section .note.GNU-stack,"",%progbits
#endif

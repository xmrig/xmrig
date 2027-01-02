/*
Copyright (c) 2026-2027 KiritakeKumi <https://github.com/KiritakeKumi>
Copyright (c) 2026-2027 XMRig       <support@xmrig.com>

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
	* Redistributions of source code must retain the above copyright
	  notice, this list of conditions and the following disclaimer.
	* Redistributions in binary form must reproduce the above copyright
	  notice, this list of conditions and the following disclaimer in the
	  documentation and/or other materials provided with the distribution.
	* Neither the name of the copyright holder nor the
	  names of its contributors may be used to endorse or promote products
	  derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/*
	Software AES for CPUs with XTheadVector (RVV 0.7.1) and 128-bit vectors: T-Head C910, C920.

	AES S-boxes are calculated with 16-entry table lookups (vrgather), using nested GF(16) inversion from
	"Accelerating AES with Vector Permute Instructions" by Mike Hamburg. Output tables are merged with MixColumns
	multiplications, and ShiftRows is merged with MixColumns rotations. All inputs and outputs are in the standard
	AES representation.

	vrgather returns 0 for out of range indices, the inversion relies on it (0x80 represents infinity).

	Encryption and decryption lanes are processed by separate functions to keep all tables in registers.
	Loop bodies process 4 independent AES lanes. Instructions are interleaved for C920: 2 vector instructions per cycle
	(1 shift per cycle), 3 cycles latency.
*/

#define DECL(x) x

/* "xtheadvector" conflicts with "v", so this must not depend on -march */
.option arch, rv64gc_xtheadvector

.text

.global DECL(xtheadvector_aes_dec_lanes)
.global DECL(xtheadvector_aes_enc_lanes)

/* v0-v3: AES states, tables are in the last registers, everything else is temporary */

#define D_P3    v15
#define D_P2    v16
#define D_P1    v17
#define D_P0    v18
#define D_T141  v19
#define D_T140  v20
#define D_T111  v21
#define D_T110  v22
#define D_T131  v23
#define D_T130  v24
#define D_T91   v25
#define D_T90   v26
#define D_HI    v27
#define D_LO    v28
#define D_INVA  v29
#define D_INV   v30
#define D_MASK  v31

#define E_P3    v18
#define E_P2    v19
#define E_P1    v20
#define E_P0    v21
#define E_D1    v22
#define E_D0    v23
#define E_S1    v24
#define E_S0    v25
#define E_HI    v26
#define E_LO63  v27
#define E_LO    v28
#define E_INVA  v29
#define E_INV   v30
#define E_MASK  v31

.macro LOAD_TABLES first, ptr
	.irp n, 14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
	.if \n >= \first
	th.vle.v       v\n, (\ptr)
	addi           \ptr, \ptr, 16
	.endif
	.endr
.endm

.macro LOAD_STATES ptr, t
	mv             \t, \ptr
	.irp n, 0,1,2,3
	th.vle.v       v\n, (\t)
	addi           \t, \t, 16
	.endr
.endm

.macro SAVE_STATES ptr
	.irp n, 0,1,2,3
	th.vse.v       v\n, (\ptr)
	addi           \ptr, \ptr, 16
	.endr
.endm

/*
	void xtheadvector_aes_dec_lanes(const uint8_t* scratchpad, uint8_t* tmp, size_t n, uint8_t* states)

	states: hash1, hash3, fill0, fill2
	Writes fill0, fill2 to tmp (32 bytes for every 64 bytes of scratchpad)
*/
.balign 64
DECL(xtheadvector_aes_dec_lanes):
	li             t0, 16
	th.vsetvli     zero, t0, e8, m1
	LOAD_STATES    a3, t1
	lla            a4, dec_keys
	addi           a5, a4, 16
	addi           t1, a4, 32
	LOAD_TABLES    15, t1
	addi           t2, a0, 16
	addi           t3, a0, 48
	addi           t4, a1, 16
.balign 16
1:
	th.vsrl.vi     v5, v0, 4
	th.vand.vv     v11, v0, D_MASK
	th.vsrl.vi     v14, v1, 4
	th.vand.vv     v9, v1, D_MASK
	th.vsrl.vi     v13, v2, 4
	th.vand.vv     v0, v2, D_MASK
	th.vrgather.vv v12, D_LO, v11
	th.vrgather.vv v1, D_HI, v5
	th.vrgather.vv v11, D_LO, v9
	th.vrgather.vv v6, D_HI, v14
	th.vrgather.vv v14, D_LO, v0
	th.vsrl.vi     v8, v3, 4
	th.vxor.vv     v0, v12, v1
	th.vand.vv     v12, v3, D_MASK
	th.vxor.vv     v7, v11, v6
	th.vrgather.vv v11, D_HI, v13
	th.vrgather.vv v13, D_HI, v8
	th.vrgather.vv v10, D_LO, v12
	th.vand.vv     v12, v0, D_MASK
	th.vxor.vv     v14, v14, v11
	th.vsrl.vi     v11, v0, 4
	th.vand.vv     v9, v7, D_MASK
	th.vsrl.vi     v3, v7, 4
	th.vxor.vv     v13, v10, v13
	th.vrgather.vv v10, D_INVA, v12
	th.vxor.vv     v12, v11, v12
	th.vsrl.vi     v1, v14, 4
	th.vand.vv     v6, v14, D_MASK
	th.vxor.vv     v4, v3, v9
	th.vrgather.vv v14, D_INVA, v9
	th.vsrl.vi     v9, v13, 4
	th.vand.vv     v13, v13, D_MASK
	th.vrgather.vv v8, D_INV, v1
	th.vxor.vv     v7, v1, v6
	th.vrgather.vv v5, D_INVA, v6
	th.vrgather.vv v2, D_INV, v11
	th.vrgather.vv v6, D_INV, v12
	th.vxor.vv     v8, v8, v5
	th.vxor.vv     v6, v6, v10
	th.vxor.vv     v10, v2, v10
	th.vrgather.vv v2, D_INV, v4
	th.vrgather.vv v0, D_INV, v8
	th.vrgather.vv v8, D_INV, v6
	th.vrgather.vv v6, D_INV, v10
	th.vxor.vv     v10, v2, v14
	th.vxor.vv     v2, v0, v7
	th.vrgather.vv v0, D_INV, v7
	th.vxor.vv     v11, v8, v11
	th.vxor.vv     v12, v6, v12
	th.vle.v       v8, (t2)
	th.vrgather.vv v7, D_INV, v10
	th.vrgather.vv v10, D_INV, v3
	th.vxor.vv     v6, v0, v5
	th.vrgather.vv v5, D_T140, v12
	th.vrgather.vv v0, D_T141, v11
	th.vxor.vv     v10, v10, v14
	th.vxor.vv     v14, v7, v3
	th.vrgather.vv v7, D_INV, v6
	th.vrgather.vv v6, D_T110, v12
	th.vxor.vv     v5, v5, v0
	th.vrgather.vv v3, D_T131, v11
	th.vrgather.vv v0, D_INV, v10
	th.vrgather.vv v10, D_T90, v12
	th.vxor.vv     v7, v7, v1
	th.vrgather.vv v1, D_T130, v12
	th.vrgather.vv v12, v5, D_P0
	th.vrgather.vv v5, D_T111, v11
	th.vxor.vv     v0, v0, v4
	th.vrgather.vv v4, D_T91, v11
	th.vxor.vv     v11, v1, v3
	th.vrgather.vv v1, D_T141, v14
	th.vxor.vv     v5, v6, v5
	th.vxor.vv     v12, v12, v8
	th.vle.v       v8, (t3)
	th.vxor.vv     v6, v10, v4
	th.vrgather.vv v3, D_T140, v0
	th.vrgather.vv v10, v11, D_P2
	th.vrgather.vv v11, D_T111, v14
	th.vrgather.vv v4, v5, D_P1
	th.vxor.vv     v1, v3, v1
	th.vrgather.vv v5, v6, D_P3
	th.vrgather.vv v6, D_T91, v14
	th.vrgather.vv v3, D_T131, v14
	th.vxor.vv     v4, v12, v4
	th.vrgather.vv v14, D_T110, v0
	th.vrgather.vv v12, v1, D_P0
	th.vxor.vv     v10, v10, v5
	th.vrgather.vv v1, D_T90, v0
	th.vrgather.vv v5, D_T130, v0
	th.vxor.vv     v11, v14, v11
	th.vxor.vv     v8, v12, v8
	th.vrgather.vv v14, D_T141, v7
	th.vxor.vv     v5, v5, v3
	th.vxor.vv     v3, v1, v6
	th.vle.v       v1, (a4)
	th.vrgather.vv v12, D_T140, v2
	th.vrgather.vv v6, v11, D_P1
	th.vxor.vv     v0, v4, v10
	th.vxor.vv     v11, v9, v13
	th.vrgather.vv v10, D_INVA, v13
	th.vrgather.vv v13, v3, D_P3
	th.vxor.vv     v14, v12, v14
	th.vrgather.vv v12, D_INV, v9
	th.vxor.vv     v6, v8, v6
	th.vrgather.vv v8, D_INV, v11
	th.vrgather.vv v4, v5, D_P2
	th.vrgather.vv v5, D_T90, v2
	th.vxor.vv     v12, v12, v10
	th.vrgather.vv v3, v14, D_P0
	th.vxor.vv     v8, v8, v10
	th.vrgather.vv v14, D_T111, v7
	th.vxor.vv     v13, v4, v13
	th.vrgather.vv v10, D_T110, v2
	th.vrgather.vv v4, D_INV, v12
	th.vrgather.vv v12, D_T130, v2
	th.vrgather.vv v2, D_INV, v8
	th.vxor.vv     v8, v3, v1
	th.vxor.vv     v14, v10, v14
	th.vrgather.vv v10, D_T131, v7
	th.vxor.vv     v11, v4, v11
	th.vrgather.vv v4, D_T91, v7
	th.vle.v       v7, (a5)
	th.vxor.vv     v9, v2, v9
	th.vxor.vv     v1, v6, v13
	th.vxor.vv     v3, v12, v10
	th.vrgather.vv v13, v14, D_P1
	th.vxor.vv     v14, v5, v4
	th.vrgather.vv v5, D_T90, v11
	th.vrgather.vv v12, D_T141, v9
	th.vrgather.vv v6, D_T140, v11
	th.vrgather.vv v10, v3, D_P2
	th.vxor.vv     v13, v8, v13
	th.vrgather.vv v3, D_T91, v9
	th.vrgather.vv v8, v14, D_P3
	th.vxor.vv     v14, v6, v12
	th.vrgather.vv v2, D_T110, v11
	th.vrgather.vv v6, D_T130, v11
	th.vrgather.vv v12, D_T131, v9
	th.vxor.vv     v11, v5, v3
	th.vrgather.vv v3, D_T111, v9
	th.vxor.vv     v9, v10, v8
	th.vrgather.vv v10, v14, D_P0
	th.vxor.vv     v12, v6, v12
	th.vxor.vv     v14, v2, v3
	th.vrgather.vv v8, v11, D_P3
	th.vxor.vv     v2, v13, v9
	th.vxor.vv     v6, v10, v7
	th.vrgather.vv v13, v12, D_P2
	th.vrgather.vv v12, v14, D_P1
	th.vxor.vv     v14, v13, v8
	th.vxor.vv     v9, v6, v12
	th.vxor.vv     v3, v9, v14
	th.vse.v       v2, (a1)
	th.vse.v       v3, (t4)
	addi           a2, a2, -1
	addi           t2, t2, 64
	addi           t3, t3, 64
	addi           a1, a1, 32
	addi           t4, t4, 32
	bnez           a2, 1b
	SAVE_STATES    a3
	ret

/*
	void xtheadvector_aes_enc_lanes(uint8_t* scratchpad, const uint8_t* tmp, size_t n, uint8_t* states)

	states: hash0 ^ 0x63, hash2 ^ 0x63, fill1, fill3
	Copies fill0, fill2 from tmp to scratchpad
*/
.balign 64
DECL(xtheadvector_aes_enc_lanes):
	li             t0, 16
	th.vsetvli     zero, t0, e8, m1
	LOAD_STATES    a3, t1
	lla            a4, enc_keys
	addi           a5, a4, 16
	addi           t1, a4, 32
	LOAD_TABLES    18, t1
	addi           t2, a0, 16
	addi           t3, a0, 32
	addi           t5, a0, 48
	addi           t4, a1, 16
.balign 16
1:
	th.vsrl.vi     v17, v0, 4
	th.vand.vv     v16, v0, E_MASK
	th.vsrl.vi     v4, v3, 4
	th.vand.vv     v10, v3, E_MASK
	th.vsrl.vi     v9, v2, 4
	th.vand.vv     v15, v2, E_MASK
	th.vand.vv     v0, v1, E_MASK
	th.vsrl.vi     v14, v1, 4
	th.vrgather.vv v13, E_HI, v17
	th.vrgather.vv v17, E_HI, v4
	th.vrgather.vv v8, E_LO, v15
	th.vrgather.vv v4, E_HI, v9
	th.vrgather.vv v15, E_LO63, v0
	th.vrgather.vv v6, E_LO63, v16
	th.vrgather.vv v0, E_HI, v14
	th.vrgather.vv v16, E_LO, v10
	th.vxor.vv     v8, v8, v4
	th.vxor.vv     v14, v6, v13
	th.vxor.vv     v15, v15, v0
	th.vxor.vv     v17, v16, v17
	th.vsrl.vi     v16, v8, 4
	th.vand.vv     v13, v8, E_MASK
	th.vand.vv     v12, v14, E_MASK
	th.vsrl.vi     v14, v14, 4
	th.vsrl.vi     v10, v17, 4
	th.vand.vv     v7, v17, E_MASK
	th.vsrl.vi     v17, v15, 4
	th.vand.vv     v15, v15, E_MASK
	th.vxor.vv     v9, v14, v12
	th.vxor.vv     v11, v16, v13
	th.vxor.vv     v4, v10, v7
	th.vrgather.vv v2, E_INV, v16
	th.vxor.vv     v8, v17, v15
	th.vrgather.vv v6, E_INVA, v13
	th.vrgather.vv v13, E_INV, v9
	th.vrgather.vv v5, E_INVA, v12
	th.vrgather.vv v12, E_INVA, v7
	th.vrgather.vv v7, E_INV, v10
	th.vrgather.vv v1, E_INV, v8
	th.vrgather.vv v3, E_INVA, v15
	th.vrgather.vv v15, E_INV, v17
	th.vrgather.vv v0, E_INV, v14
	th.vxor.vv     v7, v7, v12
	th.vxor.vv     v2, v2, v6
	th.vxor.vv     v13, v13, v5
	th.vxor.vv     v1, v1, v3
	th.vxor.vv     v0, v0, v5
	th.vxor.vv     v15, v15, v3
	th.vrgather.vv v5, E_INV, v2
	th.vrgather.vv v3, E_INV, v7
	th.vrgather.vv v2, E_INV, v1
	th.vrgather.vv v7, E_INV, v13
	th.vrgather.vv v13, E_INV, v0
	th.vrgather.vv v1, E_INV, v15
	th.vxor.vv     v15, v3, v4
	th.vrgather.vv v3, E_INV, v4
	th.vxor.vv     v17, v2, v17
	th.vrgather.vv v4, E_INV, v11
	th.vxor.vv     v14, v7, v14
	th.vxor.vv     v2, v13, v9
	th.vle.v       v7, (a0)
	th.vxor.vv     v13, v3, v12
	th.vxor.vv     v12, v1, v8
	th.vle.v       v9, (t3)
	th.vxor.vv     v8, v4, v6
	th.vxor.vv     v5, v5, v11
	th.vle.v       v6, (a4)
	th.vrgather.vv v3, E_D0, v2
	th.vrgather.vv v11, E_D1, v17
	th.vrgather.vv v4, E_INV, v13
	th.vrgather.vv v13, E_D0, v12
	th.vrgather.vv v0, E_INV, v8
	th.vrgather.vv v8, E_S1, v17
	th.vrgather.vv v17, E_S0, v2
	th.vrgather.vv v1, E_S0, v12
	th.vxor.vv     v10, v4, v10
	th.vrgather.vv v12, E_S0, v5
	th.vxor.vv     v16, v0, v16
	th.vrgather.vv v2, E_D1, v14
	th.vrgather.vv v0, E_S1, v14
	th.vrgather.vv v14, E_D0, v5
	th.vxor.vv     v13, v13, v11
	th.vxor.vv     v11, v1, v8
	th.vle.v       v1, (a5)
	th.vrgather.vv v8, E_D1, v16
	th.vrgather.vv v5, E_S1, v16
	th.vxor.vv     v16, v3, v2
	th.vxor.vv     v0, v17, v0
	th.vrgather.vv v17, E_D1, v10
	th.vrgather.vv v4, E_S1, v10
	th.vxor.vv     v12, v12, v5
	th.vrgather.vv v2, E_S0, v15
	th.vrgather.vv v3, E_D0, v15
	th.vxor.vv     v10, v14, v8
	th.vxor.vv     v5, v0, v16
	th.vrgather.vv v15, v16, E_P0
	th.vxor.vv     v8, v2, v4
	th.vxor.vv     v4, v11, v13
	th.vxor.vv     v3, v3, v17
	th.vrgather.vv v17, v13, E_P0
	th.vxor.vv     v16, v12, v10
	th.vrgather.vv v14, v10, E_P0
	th.vrgather.vv v10, v5, E_P1
	th.vrgather.vv v5, v0, E_P2
	th.vxor.vv     v15, v15, v7
	th.vrgather.vv v13, v12, E_P3
	th.vxor.vv     v7, v14, v6
	th.vrgather.vv v14, v16, E_P1
	th.vxor.vv     v17, v17, v9
	th.vrgather.vv v16, v3, E_P0
	th.vxor.vv     v9, v8, v3
	th.vrgather.vv v2, v12, E_P2
	th.vrgather.vv v3, v0, E_P3
	th.vrgather.vv v12, v11, E_P3
	th.vxor.vv     v16, v16, v1
	th.vrgather.vv v6, v11, E_P2
	th.vrgather.vv v11, v9, E_P1
	th.vrgather.vv v9, v4, E_P1
	th.vxor.vv     v15, v15, v10
	th.vrgather.vv v0, v8, E_P2
	th.vrgather.vv v10, v8, E_P3
	th.vxor.vv     v8, v5, v3
	th.vxor.vv     v17, v17, v9
	th.vxor.vv     v7, v7, v14
	th.vxor.vv     v5, v6, v12
	th.vxor.vv     v16, v16, v11
	th.vxor.vv     v4, v0, v10
	th.vxor.vv     v11, v2, v13
	th.vxor.vv     v0, v15, v8
	th.vxor.vv     v1, v17, v5
	th.vxor.vv     v3, v16, v4
	th.vxor.vv     v2, v7, v11
	th.vle.v       v4, (a1)
	th.vle.v       v5, (t4)
	th.vse.v       v4, (a0)
	th.vse.v       v2, (t2)
	th.vse.v       v5, (t3)
	th.vse.v       v3, (t5)
	addi           a2, a2, -1
	addi           a0, a0, 64
	addi           t2, t2, 64
	addi           t3, t3, 64
	addi           t5, t5, 64
	addi           a1, a1, 32
	addi           t4, t4, 32
	bnez           a2, 1b
	SAVE_STATES    a3
	ret

.section .rodata
.balign 64
dec_keys:
	/* fillAes1Rx4 keys 0 and 2 */
	.word 0x6daca553, 0x62716609, 0xdbb5552b, 0xb4f44917
	.word 0x3f1262f1, 0x9f947ec6, 0xf4c0794f, 0x3e20e345
	.byte 0x07, 0x00, 0x0d, 0x0a, 0x0b, 0x04, 0x01, 0x0e, 0x0f, 0x08, 0x05, 0x02, 0x03, 0x0c, 0x09, 0x06 /* D_P3 */
	.byte 0x0a, 0x07, 0x00, 0x0d, 0x0e, 0x0b, 0x04, 0x01, 0x02, 0x0f, 0x08, 0x05, 0x06, 0x03, 0x0c, 0x09 /* D_P2 */
	.byte 0x0d, 0x0a, 0x07, 0x00, 0x01, 0x0e, 0x0b, 0x04, 0x05, 0x02, 0x0f, 0x08, 0x09, 0x06, 0x03, 0x0c /* D_P1 */
	.byte 0x00, 0x0d, 0x0a, 0x07, 0x04, 0x01, 0x0e, 0x0b, 0x08, 0x05, 0x02, 0x0f, 0x0c, 0x09, 0x06, 0x03 /* D_P0 */
	.byte 0x00, 0xa6, 0x95, 0xb3, 0x5a, 0x69, 0x26, 0xfc, 0xe9, 0x15, 0xda, 0x7c, 0x33, 0x4f, 0xcf, 0x80 /* D_T141 */
	.byte 0x00, 0xad, 0xa9, 0xc2, 0x5f, 0x5b, 0x6b, 0xf2, 0x9d, 0x6f, 0x99, 0x34, 0x04, 0x30, 0xf6, 0xc6 /* D_T140 */
	.byte 0x00, 0xcf, 0xda, 0x5a, 0x69, 0x7c, 0x80, 0xa6, 0x33, 0x95, 0x26, 0xe9, 0x15, 0xfc, 0xb3, 0x4f /* D_T111 */
	.byte 0x00, 0xf6, 0x99, 0x5f, 0x5b, 0x34, 0xc6, 0xad, 0x04, 0xa9, 0x6b, 0x9d, 0x6f, 0xf2, 0xc2, 0x30 /* D_T110 */
	.byte 0x00, 0x81, 0x59, 0x1d, 0x4b, 0x93, 0x44, 0xca, 0x56, 0x9c, 0x8e, 0x0f, 0xd8, 0xd7, 0x12, 0xc5 /* D_T131 */
	.byte 0x00, 0x6d, 0xb9, 0x40, 0xaa, 0x7e, 0xf9, 0xc7, 0xea, 0x2d, 0x3e, 0x53, 0xd4, 0x87, 0x13, 0x94 /* D_T130 */
	.byte 0x00, 0xf5, 0x52, 0x67, 0x77, 0xd0, 0x35, 0x82, 0x10, 0x92, 0xb7, 0x42, 0xa7, 0xe5, 0x25, 0xc0 /* D_T91 */
	.byte 0x00, 0x76, 0x70, 0xa3, 0xfd, 0xfb, 0xd3, 0x8b, 0x5e, 0xd5, 0x58, 0x2e, 0x06, 0x28, 0x8d, 0xa5 /* D_T90 */
	.byte 0x00, 0x65, 0x05, 0x60, 0xe6, 0x83, 0xe3, 0x86, 0x94, 0xf1, 0x91, 0xf4, 0x72, 0x17, 0x77, 0x12 /* D_HI */
	.byte 0xe8, 0xb7, 0xbc, 0xe3, 0xec, 0xb3, 0xb8, 0xe7, 0xf2, 0xad, 0xa6, 0xf9, 0xf6, 0xa9, 0xa2, 0xfd /* D_LO */
	.byte 0x80, 0x07, 0x0b, 0x0f, 0x06, 0x0a, 0x04, 0x01, 0x09, 0x08, 0x05, 0x02, 0x0c, 0x0e, 0x0d, 0x03 /* D_INVA */
	.byte 0x80, 0x01, 0x08, 0x0d, 0x0f, 0x06, 0x05, 0x0e, 0x02, 0x0c, 0x0b, 0x0a, 0x09, 0x03, 0x07, 0x04 /* D_INV */
	.byte 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f /* D_MASK */

.balign 64
enc_keys:
	/* fillAes1Rx4 keys 1 and 3, XORed with the S-box constant */
	.word 0x6d7caf07 ^ 0x63636363, 0x846a710d ^ 0x63636363, 0x1725d378 ^ 0x63636363, 0x0da1dc4e ^ 0x63636363
	.word 0x6aef8135 ^ 0x63636363, 0xb1ba317c ^ 0x63636363, 0x16314c88 ^ 0x63636363, 0x49169154 ^ 0x63636363
	.byte 0x0f, 0x00, 0x05, 0x0a, 0x03, 0x04, 0x09, 0x0e, 0x07, 0x08, 0x0d, 0x02, 0x0b, 0x0c, 0x01, 0x06 /* E_P3 */
	.byte 0x0a, 0x0f, 0x00, 0x05, 0x0e, 0x03, 0x04, 0x09, 0x02, 0x07, 0x08, 0x0d, 0x06, 0x0b, 0x0c, 0x01 /* E_P2 */
	.byte 0x05, 0x0a, 0x0f, 0x00, 0x09, 0x0e, 0x03, 0x04, 0x0d, 0x02, 0x07, 0x08, 0x01, 0x06, 0x0b, 0x0c /* E_P1 */
	.byte 0x00, 0x05, 0x0a, 0x0f, 0x04, 0x09, 0x0e, 0x03, 0x08, 0x0d, 0x02, 0x07, 0x0c, 0x01, 0x06, 0x0b /* E_P0 */
	.byte 0x00, 0xd4, 0x6d, 0xbe, 0x51, 0xe8, 0xd3, 0x85, 0xef, 0x6a, 0x56, 0x82, 0xb9, 0x3b, 0x3c, 0x07 /* E_D1 */
	.byte 0x00, 0x95, 0x61, 0xde, 0x2e, 0xda, 0xbf, 0xbb, 0xf0, 0x4b, 0x04, 0x91, 0xf4, 0x65, 0x4f, 0x2a /* E_D0 */
	.byte 0x00, 0x6a, 0xbb, 0x5f, 0xa5, 0x74, 0xe4, 0xcf, 0xfa, 0x35, 0x2b, 0x41, 0xd1, 0x90, 0x1e, 0x8e /* E_S1 */
	.byte 0x00, 0xc7, 0xbd, 0x6f, 0x17, 0x6d, 0xd2, 0xd0, 0x78, 0xa8, 0x02, 0xc5, 0x7a, 0xbf, 0xaa, 0x15 /* E_S0 */
	.byte 0x00, 0x4d, 0x7c, 0x31, 0x7d, 0x30, 0x01, 0x4c, 0x81, 0xcc, 0xfd, 0xb0, 0xfc, 0xb1, 0x80, 0xcd /* E_HI */
	.byte 0x5b, 0x2b, 0x71, 0x01, 0xc3, 0xb3, 0xe9, 0x99, 0x53, 0x23, 0x79, 0x09, 0xcb, 0xbb, 0xe1, 0x91 /* E_LO63 */
	.byte 0x00, 0x70, 0x2a, 0x5a, 0x98, 0xe8, 0xb2, 0xc2, 0x08, 0x78, 0x22, 0x52, 0x90, 0xe0, 0xba, 0xca /* E_LO */
	.byte 0x80, 0x07, 0x0b, 0x0f, 0x06, 0x0a, 0x04, 0x01, 0x09, 0x08, 0x05, 0x02, 0x0c, 0x0e, 0x0d, 0x03 /* E_INVA */
	.byte 0x80, 0x01, 0x08, 0x0d, 0x0f, 0x06, 0x05, 0x0e, 0x02, 0x0c, 0x0b, 0x0a, 0x09, 0x03, 0x07, 0x04 /* E_INV */
	.byte 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f /* E_MASK */

#if defined(__ELF__)
.section .note.GNU-stack,"",%progbits
#endif

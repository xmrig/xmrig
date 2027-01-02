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

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "crypto/randomx/aes_hash_rv64_xtheadvector.hpp"
#include "crypto/randomx/soft_aes.h"

extern "C" {

void xtheadvector_aes_dec_lanes(const uint8_t* scratchpad, uint8_t* tmp, size_t n, uint8_t* states);
void xtheadvector_aes_enc_lanes(uint8_t* scratchpad, const uint8_t* tmp, size_t n, uint8_t* states);

}

void hashAndFillAes1Rx4_XTheadVector(void *scratchpad, size_t scratchpadSize, void *hash, void *fill_state)
{
	constexpr size_t BLOCK_SIZE = 4096;

	alignas(64) uint8_t tmp[BLOCK_SIZE / 2];

	// hash1, hash3, fill0, fill2
	alignas(16) uint32_t dec[16] = {
		0x338d996e, 0x15c7b798, 0xf59e125a, 0xace78057,
		0x630a240c, 0x07ad828d, 0x79a10005, 0x7e994948
	};

	// hash0, hash2, fill1, fill3. Hash states are kept XORed with the S-box constant
	constexpr uint32_t C = 0x63636363;
	alignas(16) uint32_t enc[16] = {
		0x92b52c0d ^ C, 0x9fa856de ^ C, 0xcc82db47 ^ C, 0xd7983aad ^ C,
		0x6a770017 ^ C, 0xae62c7d0 ^ C, 0x5079506b ^ C, 0xe8a07ce4 ^ C
	};

	uint8_t* fill = static_cast<uint8_t*>(fill_state);

	memcpy(dec + 8, fill, 16);
	memcpy(enc + 8, fill + 16, 16);
	memcpy(dec + 12, fill + 32, 16);
	memcpy(enc + 12, fill + 48, 16);

	uint8_t* p = static_cast<uint8_t*>(scratchpad);

	while (scratchpadSize > 0) {
		const size_t n = std::min(scratchpadSize, BLOCK_SIZE);

		xtheadvector_aes_dec_lanes(p, tmp, n / 64, reinterpret_cast<uint8_t*>(dec));
		xtheadvector_aes_enc_lanes(p, tmp, n / 64, reinterpret_cast<uint8_t*>(enc));

		p += n;
		scratchpadSize -= n;
	}

	memcpy(fill, dec + 8, 16);
	memcpy(fill + 16, enc + 8, 16);
	memcpy(fill + 32, dec + 12, 16);
	memcpy(fill + 48, enc + 12, 16);

	for (int i = 0; i < 8; ++i) {
		enc[i] ^= C;
	}

	rx_vec_i128 state0 = rx_load_vec_i128(reinterpret_cast<const rx_vec_i128*>(enc));
	rx_vec_i128 state1 = rx_load_vec_i128(reinterpret_cast<const rx_vec_i128*>(dec));
	rx_vec_i128 state2 = rx_load_vec_i128(reinterpret_cast<const rx_vec_i128*>(enc + 4));
	rx_vec_i128 state3 = rx_load_vec_i128(reinterpret_cast<const rx_vec_i128*>(dec + 4));

	// two extra rounds to achieve full diffusion
	const rx_vec_i128 xkey[2] = {
		rx_set_int_vec_i128(0x06890201, 0x90dc56bf, 0x8b24949f, 0xf6fa8389),
		rx_set_int_vec_i128(0xed18f99b, 0xee1043c6, 0x51f4e03c, 0x61b263d1)
	};

	for (const rx_vec_i128& key : xkey) {
		state0 = aesenc<2>(state0, key);
		state1 = aesdec<2>(state1, key);
		state2 = aesenc<2>(state2, key);
		state3 = aesdec<2>(state3, key);
	}

	rx_vec_i128* out = static_cast<rx_vec_i128*>(hash);

	rx_store_vec_i128(out + 0, state0);
	rx_store_vec_i128(out + 1, state1);
	rx_store_vec_i128(out + 2, state2);
	rx_store_vec_i128(out + 3, state3);
}

/*
Copyright (c) 2018-2020, tevador    <tevador@gmail.com>
Copyright (c) 2019-2020, SChernykh  <https://github.com/SChernykh>
Copyright (c) 2019-2020, XMRig      <https://github.com/xmrig>, <support@xmrig.com>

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

/* Original code from Argon2 reference source code package used under CC0 Licence
 * https://github.com/P-H-C/phc-winner-argon2
 * Copyright 2015
 * Daniel Dinu, Dmitry Khovratovich, Jean-Philippe Aumasson, and Samuel Neves
*/

#include <new>
#include <algorithm>
#include <stdexcept>
#include <cstring>
#include <limits>
#include <cstring>

#include "crypto/randomx/common.hpp"
#include "crypto/randomx/dataset.hpp"
#include "crypto/randomx/virtual_memory.hpp"
#include "crypto/randomx/superscalar.hpp"
#include "crypto/randomx/blake2_generator.hpp"
#include "crypto/randomx/reciprocal.h"
#include "crypto/randomx/blake2/endian.h"
#include "crypto/randomx/jit_compiler.hpp"
#include "crypto/randomx/intrin_portable.h"

#include "3rdparty/argon2/include/argon2.h"
#include "3rdparty/argon2/lib/core.h"

//static_assert(RANDOMX_ARGON_MEMORY % (RANDOMX_ARGON_LANES * ARGON2_SYNC_POINTS) == 0, "RANDOMX_ARGON_MEMORY - invalid value");
static_assert(ARGON2_BLOCK_SIZE == randomx::ArgonBlockSize, "Unexpected value of ARGON2_BLOCK_SIZE");

namespace randomx {

	template<class Allocator>
	void deallocCache(randomx_cache* cache) {
		if (cache->memory != nullptr) {
			Allocator::freeMemory(cache->memory, RANDOMX_CACHE_MAX_SIZE);
		}

		delete cache->jit;
	}

	template void deallocCache<DefaultAllocator>(randomx_cache* cache);
	template void deallocCache<LargePageAllocator>(randomx_cache* cache);

	void initCache(randomx_cache* cache, const void* key, size_t keySize) {
		argon2_context context;

		context.out = nullptr;
		context.outlen = 0;
		context.pwd = CONST_CAST(uint8_t *)key;
		context.pwdlen = (uint32_t)keySize;
		context.salt = CONST_CAST(uint8_t *)RandomX_CurrentConfig.ArgonSalt;
		context.saltlen = (uint32_t)strlen(RandomX_CurrentConfig.ArgonSalt);
		context.secret = nullptr;
		context.secretlen = 0;
		context.ad = nullptr;
		context.adlen = 0;
		context.t_cost = RandomX_CurrentConfig.ArgonIterations;
		context.m_cost = RandomX_CurrentConfig.ArgonMemory;
		context.lanes = RandomX_CurrentConfig.ArgonLanes;
		context.threads = 1;
		context.allocate_cbk = nullptr;
		context.free_cbk = nullptr;
		context.flags = ARGON2_DEFAULT_FLAGS;
		context.version = ARGON2_VERSION_NUMBER;

		argon2_ctx_mem(&context, Argon2_d, cache->memory, RandomX_CurrentConfig.ArgonMemory * 1024);

		randomx::Blake2Generator gen(key, keySize);
		for (uint32_t i = 0; i < RandomX_CurrentConfig.CacheAccesses; ++i) {
			randomx::generateSuperscalar(cache->programs[i], gen);
		}
	}

	void initCacheCompile(randomx_cache* cache, const void* key, size_t keySize) {
		initCache(cache, key, keySize);

#		ifdef XMRIG_SECURE_JIT
		cache->jit->enableWriting();
#		endif

		cache->jit->generateSuperscalarHash(cache->programs);
		cache->jit->generateDatasetInitCode();
		cache->datasetInit  = cache->jit->getDatasetInitFunc();

#		ifdef XMRIG_SECURE_JIT
		cache->jit->enableExecution();
#		endif
	}

	constexpr uint64_t superscalarMul0 = 6364136223846793005ULL;
	constexpr uint64_t superscalarAdd1 = 9298411001130361340ULL;
	constexpr uint64_t superscalarAdd2 = 12065312585734608966ULL;
	constexpr uint64_t superscalarAdd3 = 9306329213124626780ULL;
	constexpr uint64_t superscalarAdd4 = 5281919268842080866ULL;
	constexpr uint64_t superscalarAdd5 = 10536153434571861004ULL;
	constexpr uint64_t superscalarAdd6 = 3398623926847679864ULL;
	constexpr uint64_t superscalarAdd7 = 9549104520008361294ULL;

	static inline uint8_t* getMixBlock(uint64_t registerValue, uint8_t *memory) {
		const uint32_t mask = (RandomX_CurrentConfig.ArgonMemory * randomx::ArgonBlockSize) / CacheLineSize - 1;
		return memory + (registerValue & mask) * CacheLineSize;
	}

	// Independent items run the same program. Keep each register contiguous
	// across the batch so one instruction dispatch updates all N items.
	template<size_t N>
	static void initDatasetItems(randomx_cache* cache, uint8_t* out, uint64_t itemNumber) {
		int_reg_t registers[RegistersCount][N];
		for (size_t i = 0; i < N; ++i) {
			registers[0][i] = (itemNumber + i + 1) * superscalarMul0;
			registers[1][i] = registers[0][i] ^ superscalarAdd1;
			registers[2][i] = registers[0][i] ^ superscalarAdd2;
			registers[3][i] = registers[0][i] ^ superscalarAdd3;
			registers[4][i] = registers[0][i] ^ superscalarAdd4;
			registers[5][i] = registers[0][i] ^ superscalarAdd5;
			registers[6][i] = registers[0][i] ^ superscalarAdd6;
			registers[7][i] = registers[0][i] ^ superscalarAdd7;
		}

		const int_reg_t* addressReg = nullptr;
		for (unsigned j = 0; j < RandomX_CurrentConfig.CacheAccesses; ++j) {
			const uint8_t* mixBlocks[N];
			for (size_t i = 0; i < N; ++i) {
				mixBlocks[i] = getMixBlock(addressReg ? addressReg[i] : itemNumber + i, cache->memory);
				rx_prefetch_nta(mixBlocks[i]);
			}

			SuperscalarProgram& prog = cache->programs[j];
			executeSuperscalar(registers, prog);

			for (size_t i = 0; i < N; ++i) {
				for (unsigned q = 0; q < RegistersCount; ++q)
					registers[q][i] ^= load64_native(mixBlocks[i] + sizeof(int_reg_t) * q);
			}

			addressReg = registers[prog.getAddressRegister()];
		}

		for (size_t i = 0; i < N; ++i) {
			for (unsigned q = 0; q < RegistersCount; ++q)
				store64_native(out + i * CacheLineSize + sizeof(int_reg_t) * q, registers[q][i]);
		}
	}

	void initDatasetItem(randomx_cache* cache, uint8_t* out, uint64_t itemNumber) {
		initDatasetItems<1>(cache, out, itemNumber);
	}

	void initDataset(randomx_cache* cache, uint8_t* dataset, uint32_t startItem, uint32_t endItem) {
		while (startItem < endItem && endItem - startItem >= SuperscalarBatchSize) {
			initDatasetItems<SuperscalarBatchSize>(cache, dataset, startItem);
			startItem += SuperscalarBatchSize;
			dataset += SuperscalarBatchSize * CacheLineSize;
		}

		for (; startItem < endItem; ++startItem, dataset += CacheLineSize)
			initDatasetItem(cache, dataset, startItem);
	}
}

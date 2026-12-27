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

#include "crypto/randomx/vm_compiled.hpp"
#include "crypto/randomx/aes_hash.hpp"
#include "crypto/randomx/common.hpp"
#include "crypto/rx/Profiler.h"

namespace randomx {

	static_assert(sizeof(MemoryRegisters) == 2 * sizeof(addr_t) + sizeof(uintptr_t), "Invalid alignment of struct randomx::MemoryRegisters");
	static_assert(sizeof(RegisterFile) == 256, "Invalid alignment of struct randomx::RegisterFile");

	template<int softAes>
	void CompiledVm<softAes>::setDataset(randomx_dataset* dataset) {
		datasetPtr = dataset;
	}

	template<int softAes>
	void CompiledVm<softAes>::run(void* seed) {
		PROFILE_SCOPE(RandomX_run);

		compiler.prepare();
		VmBase<softAes>::generateProgram(seed);
		randomx_vm::initialize();
		compiler.generateProgram(program, config, randomx_vm::getFlags());
		mem.memory = datasetPtr->memory + datasetOffset;
		execute();
	}

	template<int softAes>
	void CompiledVm<softAes>::execute() {
		PROFILE_SCOPE(RandomX_JIT_execute);

#		if defined(XMRIG_ARM) || defined(XMRIG_RISCV)
		memcpy(reg.f, config.eMask, sizeof(config.eMask));
#		endif

		const uint8_t* p = mem.memory;

		// dataset prefetch for the first iteration of the main loop
		rx_prefetch_nta(p + (mem.ma & (RandomX_ConfigurationBase::DatasetBaseSize - 64)));

		// dataset prefetch for the second iteration of the main loop (RandomX v2)
		if (RandomX_CurrentConfig.Tweak_V2_PREFETCH) {
			rx_prefetch_nta(p + (mem.mx & (RandomX_ConfigurationBase::DatasetBaseSize - 64)));
		}

		compiler.getProgramFunc()(reg, mem, scratchpad, RandomX_CurrentConfig.ProgramIterations);
	}

#ifdef XMRIG_ARM64_RX_PAIR
	struct alignas(64) PairState {
		RegisterFile reg;
		uint8_t* dataset;
		uint8_t* scratchpad;
		uint64_t mxma;
		uint64_t spMix;
		uint64_t fpcr;
		uint64_t remaining;
		PairState* other;
		uint8_t* resume;
	};

	// LDP and STP access each pair of adjacent fields in a single instruction.
	static_assert(offsetof(PairState, reg) == 0 && offsetof(PairState, dataset) == RX_PAIR_DATASET &&
		offsetof(PairState, scratchpad) == RX_PAIR_DATASET + 8, "Invalid ARM64 memory pointers");
	static_assert(offsetof(PairState, mxma) == RX_PAIR_MXMA && offsetof(PairState, spMix) == RX_PAIR_MXMA + 8 &&
		offsetof(PairState, fpcr) == RX_PAIR_FPCR && offsetof(PairState, remaining) == RX_PAIR_REMAINING, "Invalid ARM64 iteration state");
	static_assert(offsetof(PairState, other) == RX_PAIR_OTHER && offsetof(PairState, resume) == RX_PAIR_OTHER + 8,
		"Invalid ARM64 program pointers");

	template<>
	void CompiledVm<0>::runPair(CompiledVm& other, uint64_t (&first)[8], uint64_t (&second)[8]) {
		PairState states[2];
		states[0].other = &states[1];
		states[1].other = &states[0];

		resetRoundingMode();
		uint64_t fpcr;
		asm volatile("mrs %0, fpcr\n\trbit %0, %0" : "=r"(fpcr));
		states[0].fpcr = states[1].fpcr = fpcr;

		const uint32_t iterations = RandomX_CurrentConfig.ProgramIterations;
		const auto prepare = [iterations](CompiledVm& vm, PairState& state, void* seed) {
			vm.compiler.prepare();
			vm.generateProgram(seed);
			vm.initialize();
			vm.compiler.generateProgram(vm.program, vm.config, vm.getFlags(), true);

			memset(state.reg.r, 0, sizeof(state.reg.r));
			memcpy(state.reg.a, vm.reg.a, sizeof(state.reg.a));
			memcpy(state.reg.f, vm.config.eMask, sizeof(vm.config.eMask));
			state.dataset = vm.datasetPtr->memory + vm.datasetOffset;
			state.scratchpad = vm.scratchpad;
			state.mxma = (uint64_t(vm.mem.ma) << 32) | vm.mem.mx;
			state.spMix = state.mxma;
			state.remaining = iterations;
			rx_prefetch_nta(state.dataset + (vm.mem.ma & CacheLineAlignMask));

			// Each program jumps to the other program's resume address.
			return vm.compiler.getPairFunc(state.other->resume);
		};

		for (uint32_t chain = 0; chain < RandomX_CurrentConfig.ProgramCount; ++chain) {
			auto entry = prepare(*this, states[0], first);
			prepare(other, states[1], second);
			entry(states);

			if (chain + 1 < RandomX_CurrentConfig.ProgramCount) {
				rx_blake2b_wrapper::run(first, sizeof(first), &states[0].reg, sizeof(RegisterFile));
				rx_blake2b_wrapper::run(second, sizeof(second), &states[1].reg, sizeof(RegisterFile));
			}
		}

		reg = states[0].reg;
		other.reg = states[1].reg;
	}

	template<>
	void CompiledVm<0>::hashAndFillPair(CompiledVm& other, uint8_t* output, uint64_t (&fillState)[2][8]) {
		hashAndFillAes1Rx4Pair(scratchpad, other.scratchpad, ScratchpadSize, &reg.a, &other.reg.a, fillState);
		rx_blake2b_wrapper::run(output, RANDOMX_HASH_SIZE, &reg, sizeof(RegisterFile));
		rx_blake2b_wrapper::run(output + RANDOMX_HASH_SIZE, RANDOMX_HASH_SIZE, &other.reg, sizeof(RegisterFile));
	}
#endif

	template class CompiledVm<false>;
	template class CompiledVm<true>;
}

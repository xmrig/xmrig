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

#include "crypto/randomx/jit_compiler_a64.hpp"
#include "crypto/common/VirtualMemory.h"
#include "crypto/randomx/program.hpp"
#include "crypto/randomx/reciprocal.h"
#include "crypto/randomx/superscalar.hpp"
#include "crypto/randomx/virtual_memory.hpp"
#include "crypto/randomx/soft_aes.h"

static bool hugePagesJIT = false;
static int optimizedDatasetInit = -1;

void randomx_set_huge_pages_jit(bool hugePages)
{
	hugePagesJIT = hugePages;
}

void randomx_set_optimized_dataset_init(int value)
{
	optimizedDatasetInit = value;
}

namespace ARMV8A {

constexpr uint32_t B           = 0x14000000;
constexpr uint32_t EOR         = 0xCA000000;
constexpr uint32_t EOR32       = 0x4A000000;
constexpr uint32_t ADD         = 0x8B000000;
constexpr uint32_t SUB         = 0xCB000000;
constexpr uint32_t MUL         = 0x9B007C00;
constexpr uint32_t UMULH       = 0x9BC07C00;
constexpr uint32_t SMULH       = 0x9B407C00;
constexpr uint32_t MOVZ        = 0xD2800000;
constexpr uint32_t MOVN        = 0x92800000;
constexpr uint32_t MOVK        = 0xF2800000;
constexpr uint32_t ADD_IMM_LO  = 0x91000000;
constexpr uint32_t ADD_IMM_HI  = 0x91400000;
constexpr uint32_t SUB_IMM_LO  = 0xD1000000;
constexpr uint32_t SUB_IMM_HI  = 0xD1400000;
constexpr uint32_t LDR_LITERAL = 0x58000000;
constexpr uint32_t ROR         = 0x9AC02C00;
constexpr uint32_t ROR_IMM     = 0x93C00000;
constexpr uint32_t MOV_REG     = 0xAA0003E0;
constexpr uint32_t FADD        = 0x4E60D400;
constexpr uint32_t FSUB        = 0x4EE0D400;
constexpr uint32_t FEOR        = 0x6E201C00;
constexpr uint32_t FMUL        = 0x6E60DC00;
constexpr uint32_t FDIV        = 0x6E60FC00;
constexpr uint32_t FSQRT       = 0x6EE1F800;

}

namespace randomx {

static const size_t CodeSize = ((uint8_t*)randomx_init_dataset_aarch64_end) - ((uint8_t*)randomx_program_aarch64);
static const size_t MainLoopBegin = ((uint8_t*)randomx_program_aarch64_main_loop) - ((uint8_t*)randomx_program_aarch64);
static const size_t PrologueSize = ((uint8_t*)randomx_program_aarch64_vm_instructions) - ((uint8_t*)randomx_program_aarch64);
static const size_t ImulRcpLiteralsEnd = ((uint8_t*)randomx_program_aarch64_imul_rcp_literals_end) - ((uint8_t*)randomx_program_aarch64);

static size_t CalcDatasetItemSize()
{
	return
	// Prologue
	((uint8_t*)randomx_calc_dataset_item_aarch64_prefetch - (uint8_t*)randomx_calc_dataset_item_aarch64) +
	// Main loop
	RandomX_ConfigurationBase::CacheAccesses * (
		// Main loop prologue
		((uint8_t*)randomx_calc_dataset_item_aarch64_mix - ((uint8_t*)randomx_calc_dataset_item_aarch64_prefetch)) + 4 +
		// Inner main loop (instructions)
		((RandomX_ConfigurationBase::SuperscalarMaxLatency * 3) + 2) * 16 +
		// Main loop epilogue
		((uint8_t*)randomx_calc_dataset_item_aarch64_store_result - (uint8_t*)randomx_calc_dataset_item_aarch64_mix) + 4
	) +
	// Epilogue
	((uint8_t*)randomx_calc_dataset_item_aarch64_end - (uint8_t*)randomx_calc_dataset_item_aarch64_store_result);
}

static size_t CalcDatasetItemPairSize()
{
	const auto prologue = (uint8_t*)randomx_calc_dataset_pair_aarch64_mix - (uint8_t*)randomx_init_dataset_aarch64_pair;
	const auto mix = (uint8_t*)randomx_calc_dataset_pair_aarch64_store - (uint8_t*)randomx_calc_dataset_pair_aarch64_mix;
	const auto epilogue = (uint8_t*)randomx_calc_dataset_pair_aarch64_end - (uint8_t*)randomx_calc_dataset_pair_aarch64_store;
	constexpr size_t maxInstructions = RandomX_ConfigurationBase::SuperscalarMaxLatency * 3 + 2;
	constexpr size_t maxBytesPerInstruction = sizeof(uint64_t) + 3 * sizeof(uint32_t);
	// Six prefetch instructions, one branch past the literals, and two updates of registerValue.
	constexpr size_t stageInstructions = 9;
	return prologue + RandomX_ConfigurationBase::CacheAccesses *
		(mix + stageInstructions * sizeof(uint32_t) + maxInstructions * maxBytesPerInstruction) + epilogue;
}

constexpr uint8_t IntRegMap[8] = { 4, 5, 6, 7, 12, 13, 14, 15 };

JitCompilerA64::JitCompilerA64(bool hugePagesEnable, bool) :
	hugePages(hugePagesJIT && hugePagesEnable),
	literalPos(ImulRcpLiteralsEnd)
{
}

JitCompilerA64::~JitCompilerA64()
{
	freePagedMemory(code, allocatedSize);
}

void JitCompilerA64::generateProgram(Program& program, ProgramConfiguration& config, uint32_t flags, bool pair)
{
	if (!allocatedSize) {
		allocate(CodeSize);
	}
#ifdef XMRIG_SECURE_JIT
	else {
		enableWriting();
	}
#endif

	vm_flags = flags;
#ifdef XMRIG_ARM64_RX_PAIR
	paired = pair;
#endif

	const uint32_t maskPos = MainLoopBegin + sizeof(uint32_t);
	uint32_t codePos = maskPos;

	uint32_t mask = ((RandomX_CurrentConfig.Log2_ScratchpadL3 - 7) << 10);
	// and w16, w10, ScratchpadL3Mask64
	emit32(0x121A0000 | 16 | (10 << 5) | mask, code, codePos);

	// and w17, w20, ScratchpadL3Mask64
	emit32(0x121A0000 | 17 | (20 << 5) | mask, code, codePos);

#ifdef XMRIG_ARM64_RX_PAIR
	if (paired) {
		const auto start = (uint8_t*)randomx_program_aarch64;
		const auto size = codePos - maskPos;
		memcpy(code + ((uint8_t*)randomx_program_aarch64_pair_mask1 - start), code + maskPos, size);
		memcpy(code + ((uint8_t*)randomx_program_aarch64_pair_mask2 - start), code + maskPos, size);
	}
#endif

	codePos = PrologueSize;
	literalPos = ImulRcpLiteralsEnd;
	num32bitLiterals = 64; // effectively disabled because it's slower than plain movn/movz+movk

	for (uint32_t i = 0; i < RegistersCount; ++i)
		reg_changed_offset[i] = codePos;

	for (uint32_t i = 0; i < program.getSize(); ++i)
	{
		Instruction& instr = program(i);
		(this->*engine[instr.opcode])(instr, codePos);
	}

	// Update spMix2
	// eor w20, config.readReg2, config.readReg3
	emit32(ARMV8A::EOR32 | 20 | (IntRegMap[config.readReg2] << 5) | (IntRegMap[config.readReg3] << 16), code, codePos);

	// Jump back to the main loop
	const uint32_t offset = (((uint8_t*)randomx_program_aarch64_vm_instructions_end) - ((uint8_t*)randomx_program_aarch64)) - codePos;
	emit32(ARMV8A::B | (offset / 4), code, codePos);

	generatedProgramEnd = codePos;

	mask = ((RandomX_CurrentConfig.Log2_DatasetBaseSize - 7) << 10);
	// and w20, w20, CacheLineAlignMask
	codePos = (((uint8_t*)randomx_program_aarch64_cacheline_align_mask1) - ((uint8_t*)randomx_program_aarch64));
	emit32(0x121A0000 | 20 | (20 << 5) | mask, code, codePos);

	// and w10, w10, CacheLineAlignMask
	codePos = (((uint8_t*)randomx_program_aarch64_cacheline_align_mask2) - ((uint8_t*)randomx_program_aarch64));
	emit32(0x121A0000 | 10 | (10 << 5) | mask, code, codePos);

	// Update spMix1
	// eor x10, config.readReg0, config.readReg1
	codePos = ((uint8_t*)randomx_program_aarch64_update_spMix1) - ((uint8_t*)randomx_program_aarch64);
	emit32(ARMV8A::EOR | 10 | (IntRegMap[config.readReg0] << 5) | (IntRegMap[config.readReg1] << 16), code, codePos);

	codePos = ((uint8_t*)randomx_program_aarch64_v2_FE_mix) - ((uint8_t*)randomx_program_aarch64);

	// Enable RandomX v2 AES tweak
	if (RandomX_CurrentConfig.Tweak_V2_AES) {
		if (flags & RANDOMX_FLAG_HARD_AES) {
			// Disable the jump to RandomX v1 FE mix code by writing "movi v28.4s, 0" instruction
			emit32(0x4F00041C, code, codePos);
		}
		else {
			// Jump to RandomX v2 FE mix soft AES code by writing "b randomx_program_aarch64_v2_FE_mix_soft_aes" instruction
			uint32_t offset = (uint8_t*)randomx_program_aarch64_v2_FE_mix_soft_aes - (uint8_t*)randomx_program_aarch64_v2_FE_mix;
			emit32(ARMV8A::B | (offset / 4), code, codePos);

			offset = (uint8_t*)randomx_program_aarch64_aes_lut_pointers - (uint8_t*)randomx_program_aarch64;

			*(uint64_t*)(code + offset + 0) = (uint64_t) &lutEnc[0][0];
			*(uint64_t*)(code + offset + 8) = (uint64_t) &lutDec[0][0];
		}
	}
	else {
		auto mix = randomx_program_aarch64_v1_FE_mix;
#ifdef XMRIG_ARM64_RX_PAIR
		if (paired) {
			mix = randomx_program_aarch64_pair_mix;
		}
#endif
		const uint32_t offset = (uint8_t*)mix - (uint8_t*)randomx_program_aarch64_v2_FE_mix;
		emit32(ARMV8A::B | (offset / 4), code, codePos);
	}

	// Apply v2 prefetch tweak
	if (RandomX_CurrentConfig.Tweak_V2_PREFETCH) {
		uint32_t dst = (((uint8_t*)randomx_program_aarch64_vm_instructions_end) - ((uint8_t*)randomx_program_aarch64));
		uint32_t src = (((uint8_t*)randomx_program_aarch64_vm_instructions_end_v2) - ((uint8_t*)randomx_program_aarch64));
		memcpy(code + dst, code + src, 16);
	}
	else {
		uint32_t dst = (((uint8_t*)randomx_program_aarch64_vm_instructions_end) - ((uint8_t*)randomx_program_aarch64));
		uint32_t src = (((uint8_t*)randomx_program_aarch64_vm_instructions_end_v1) - ((uint8_t*)randomx_program_aarch64));
		memcpy(code + dst, code + src, 16);
	}

#	ifndef XMRIG_SECURE_JIT
	flushInstructionCache();
#	endif
}

#ifdef XMRIG_ARM64_RX_PAIR
bool JitCompilerA64::preparePair()
{
	if (allocatedSize) {
		return true;
	}

	try {
		allocate(CodeSize);
#		ifdef XMRIG_SECURE_JIT
		enableExecution();
#		endif
		return true;
	}
	catch (const std::runtime_error&) {
		return false;
	}
}

JitCompilerA64::PairFunc JitCompilerA64::getPairFunc(uint8_t*& resume) const
{
#	ifdef XMRIG_SECURE_JIT
	enableExecution();
#	endif

	const auto start = (uint8_t*)randomx_program_aarch64;
	resume = code + ((uint8_t*)randomx_program_aarch64_pair_resume - start);
	return reinterpret_cast<PairFunc>(code + ((uint8_t*)randomx_program_aarch64_pair - start));
}
#endif

void JitCompilerA64::generateProgramLight(Program& program, ProgramConfiguration& config, uint32_t datasetOffset, uint32_t flags)
{
	if (!allocatedSize) {
		allocate(CodeSize);
	}
#ifdef XMRIG_SECURE_JIT
	else {
		enableWriting();
	}
#endif

	vm_flags = flags;
#ifdef XMRIG_ARM64_RX_PAIR
	paired = false;
#endif

	uint32_t codePos = MainLoopBegin + 4;

	// and w16, w10, ScratchpadL3Mask64
	emit32(0x121A0000 | 16 | (10 << 5) | ((RandomX_CurrentConfig.Log2_ScratchpadL3 - 7) << 10), code, codePos);

	// and w17, w20, ScratchpadL3Mask64
	emit32(0x121A0000 | 17 | (20 << 5) | ((RandomX_CurrentConfig.Log2_ScratchpadL3 - 7) << 10), code, codePos);

	codePos = PrologueSize;
	literalPos = ImulRcpLiteralsEnd;
	num32bitLiterals = 64; // effectively disabled because it's slower than plain movn/movz+movk

	for (uint32_t i = 0; i < RegistersCount; ++i)
		reg_changed_offset[i] = codePos;

	for (uint32_t i = 0; i < program.getSize(); ++i)
	{
		Instruction& instr = program(i);
		(this->*engine[instr.opcode])(instr, codePos);
	}

	// Update spMix2
	// eor w20, config.readReg2, config.readReg3
	emit32(ARMV8A::EOR32 | 20 | (IntRegMap[config.readReg2] << 5) | (IntRegMap[config.readReg3] << 16), code, codePos);

	// Apply v2 prefetch tweak
	if (RandomX_CurrentConfig.Tweak_V2_PREFETCH) {
		uint32_t dst = (((uint8_t*)randomx_program_aarch64_vm_instructions_end_light_tweak) - ((uint8_t*)randomx_program_aarch64));
		uint32_t src = (((uint8_t*)randomx_program_aarch64_vm_instructions_end_light_v2) - ((uint8_t*)randomx_program_aarch64));
		memcpy(code + dst, code + src, 8);
	}
	else {
		uint32_t dst = (((uint8_t*)randomx_program_aarch64_vm_instructions_end_light_tweak) - ((uint8_t*)randomx_program_aarch64));
		uint32_t src = (((uint8_t*)randomx_program_aarch64_vm_instructions_end_light_v1) - ((uint8_t*)randomx_program_aarch64));
		memcpy(code + dst, code + src, 8);
	}

	// Jump back to the main loop
	const uint32_t offset = (((uint8_t*)randomx_program_aarch64_vm_instructions_end_light) - ((uint8_t*)randomx_program_aarch64)) - codePos;
	emit32(ARMV8A::B | (offset / 4), code, codePos);

	generatedProgramEnd = codePos;

	// and w2, w2, CacheLineAlignMask
	codePos = (((uint8_t*)randomx_program_aarch64_light_cacheline_align_mask) - ((uint8_t*)randomx_program_aarch64));
	emit32(0x121A0000 | 2 | (2 << 5) | ((RandomX_CurrentConfig.Log2_DatasetBaseSize - 7) << 10), code, codePos);

	// Update spMix1
	// eor x10, config.readReg0, config.readReg1
	codePos = ((uint8_t*)randomx_program_aarch64_update_spMix1) - ((uint8_t*)randomx_program_aarch64);
	emit32(ARMV8A::EOR | 10 | (IntRegMap[config.readReg0] << 5) | (IntRegMap[config.readReg1] << 16), code, codePos);

	codePos = ((uint8_t*)randomx_program_aarch64_v2_FE_mix) - ((uint8_t*)randomx_program_aarch64);

	// Enable RandomX v2 AES tweak
	if (RandomX_CurrentConfig.Tweak_V2_AES) {
		if (vm_flags & RANDOMX_FLAG_HARD_AES) {
			// Disable the jump to RandomX v1 FE mix code by writing "movi v28.4s, 0" instruction
			emit32(0x4F00041C, code, codePos);
		}
		else {
			// Jump to RandomX v2 FE mix soft AES code by writing "b randomx_program_aarch64_v2_FE_mix_soft_aes" instruction
			uint32_t offset = (uint8_t*)randomx_program_aarch64_v2_FE_mix_soft_aes - (uint8_t*)randomx_program_aarch64_v2_FE_mix;
			emit32(ARMV8A::B | (offset / 4), code, codePos);

			offset = (uint8_t*)randomx_program_aarch64_aes_lut_pointers - (uint8_t*)randomx_program_aarch64;

			*(uint64_t*)(code + offset + 0) = (uint64_t) &lutEnc[0][0];
			*(uint64_t*)(code + offset + 8) = (uint64_t) &lutDec[0][0];
		}
	}
	else {
		// Restore the jump to RandomX v1 FE mix code
		const uint32_t offset = (uint8_t*)randomx_program_aarch64_v1_FE_mix - (uint8_t*)randomx_program_aarch64_v2_FE_mix;
		emit32(ARMV8A::B | (offset / 4), code, codePos);
	}

	// Apply dataset offset
	codePos = ((uint8_t*)randomx_program_aarch64_light_dataset_offset) - ((uint8_t*)randomx_program_aarch64);

	datasetOffset /= CacheLineSize;
	const uint32_t imm_lo = datasetOffset & ((1 << 12) - 1);
	const uint32_t imm_hi = datasetOffset >> 12;

	emit32(ARMV8A::ADD_IMM_LO | 2 | (2 << 5) | (imm_lo << 10), code, codePos);
	emit32(ARMV8A::ADD_IMM_HI | 2 | (2 << 5) | (imm_hi << 10), code, codePos);

#	ifndef XMRIG_SECURE_JIT
	flushInstructionCache();
#	endif
}

template<size_t N>
void JitCompilerA64::generateDatasetItemPair(SuperscalarProgram(&programs)[N], uint32_t& codePos)
{
	static constexpr uint8_t laneB[8] = { 14, 15, 16, 17, 21, 22, 23, 24 };
	constexpr uint32_t cacheMemoryReg = 8;
	constexpr uint32_t registerValueAReg = 10;
	constexpr uint32_t mixBlockAReg = 11;
	constexpr uint32_t tmp_reg = 12;
	constexpr uint32_t registerValueBReg = 25;
	constexpr uint32_t mixBlockBReg = 26;

	const auto copyTemplate = [&](const uint8_t* begin, const uint8_t* end) {
		const auto size = end - begin;
		memcpy(code + codePos, begin, size);
		codePos += size;
	};

	const auto* const entry = (const uint8_t*)randomx_init_dataset_aarch64_pair;
	const auto* const mix = (const uint8_t*)randomx_calc_dataset_pair_aarch64_mix;
	const auto* const store = (const uint8_t*)randomx_calc_dataset_pair_aarch64_store;

	pairDatasetInitOffset = codePos;
	copyTemplate(entry, mix);

	uint32_t tail = pairDatasetInitOffset + ((const uint8_t*)randomx_init_dataset_aarch64_pair_tail_call - entry);
	const int32_t tailOffset = static_cast<int32_t>(CodeSize) - static_cast<int32_t>(tail);
	// bl to the generated single-item routine at CodeSize
	emit32(0x94000000 | ((tailOffset / 4) & ((1U << 26) - 1)), code, tail);

	const uint32_t cacheMask = (RandomX_CurrentConfig.Log2_CacheSize - 1) << 10;
	const auto prefetch = [&](uint32_t address, uint32_t value) {
		// and address, value, CacheSize / CacheLineSize - 1
		emit32(0x92400000 | address | (value << 5) | cacheMask, code, codePos);
		// add address, cacheMemoryReg, address, lsl 6
		emit32(ARMV8A::ADD | address | (cacheMemoryReg << 5) | (6 << 10) | (address << 16), code, codePos);
		// prfm pldl1strm, [address]
		emit32(0xF9800001 | (address << 5), code, codePos);
	};
	const auto emitBoth = [&](uint32_t opcode, uint32_t dst, uint32_t src) {
		emit32(opcode | dst | (dst << 5) | (src << 16), code, codePos);
		emit32(opcode | laneB[dst] | (laneB[dst] << 5) | (laneB[src] << 16), code, codePos);
	};
	const auto emitBothWithTemp = [&](uint32_t opcode, uint32_t dst) {
		emit32(opcode | dst | (dst << 5) | (tmp_reg << 16), code, codePos);
		emit32(opcode | laneB[dst] | (laneB[dst] << 5) | (tmp_reg << 16), code, codePos);
	};

	for (size_t i = 0; i < RandomX_ConfigurationBase::CacheAccesses; ++i)
	{
		prefetch(mixBlockAReg, registerValueAReg);
		prefetch(mixBlockBReg, registerValueBReg);
		SuperscalarProgram& program = programs[i];
		const size_t size = program.getSize();
		const uint32_t jump = codePos;
		codePos += 4;

		for (size_t j = 0; j < size; ++j) {
			const Instruction& instr = program(j);
			if (static_cast<SuperscalarInstructionType>(instr.opcode) == SuperscalarInstructionType::IMUL_RCP) {
				emit64(randomx_reciprocal(instr.getImm32()), code, codePos);
			}
		}

		uint32_t literalPos = jump;
		emit32(ARMV8A::B | ((codePos - jump) / 4), code, literalPos);
		for (size_t j = 0; j < size; ++j) {
			const Instruction& instr = program(j);
			const uint32_t dst = instr.dst;
			const uint32_t src = instr.src;
			switch (static_cast<SuperscalarInstructionType>(instr.opcode)) {
			case SuperscalarInstructionType::ISUB_R:
				emitBoth(ARMV8A::SUB, dst, src);
				break;
			case SuperscalarInstructionType::IXOR_R:
				emitBoth(ARMV8A::EOR, dst, src);
				break;
			case SuperscalarInstructionType::IADD_RS:
				emitBoth(ARMV8A::ADD | (instr.getModShift() << 10), dst, src);
				break;
			case SuperscalarInstructionType::IMUL_R:
				emitBoth(ARMV8A::MUL, dst, src);
				break;
			case SuperscalarInstructionType::IMULH_R:
				emitBoth(ARMV8A::UMULH, dst, src);
				break;
			case SuperscalarInstructionType::ISMULH_R:
				emitBoth(ARMV8A::SMULH, dst, src);
				break;
			case SuperscalarInstructionType::IROR_C:
				emitBoth(ARMV8A::ROR_IMM | ((instr.getImm32() & 63) << 10), dst, dst);
				break;
			case SuperscalarInstructionType::IADD_C7:
			case SuperscalarInstructionType::IADD_C8:
			case SuperscalarInstructionType::IADD_C9:
				emitMovImmediate(tmp_reg, instr.getImm32(), code, codePos);
				emitBothWithTemp(ARMV8A::ADD, dst);
				break;
			case SuperscalarInstructionType::IXOR_C7:
			case SuperscalarInstructionType::IXOR_C8:
			case SuperscalarInstructionType::IXOR_C9:
				emitMovImmediate(tmp_reg, instr.getImm32(), code, codePos);
				emitBothWithTemp(ARMV8A::EOR, dst);
				break;
			case SuperscalarInstructionType::IMUL_RCP:
				{
					const uint32_t offset = ((literalPos - codePos) / 4) & ((1 << 19) - 1);
					// ldr tmp_reg, reciprocal
					emit32(ARMV8A::LDR_LITERAL | tmp_reg | (offset << 5), code, codePos);
					literalPos += sizeof(uint64_t);
					emitBothWithTemp(ARMV8A::MUL, dst);
				}
				break;
			default:
				break;
			}
		}

		copyTemplate(mix, store);
		const size_t address = program.getAddressRegister();
		emit32(ARMV8A::MOV_REG | registerValueAReg | (address << 16), code, codePos);
		emit32(ARMV8A::MOV_REG | registerValueBReg | (laneB[address] << 16), code, codePos);
	}

	copyTemplate(store, (const uint8_t*)randomx_calc_dataset_pair_aarch64_end);
}

template<size_t N>
void JitCompilerA64::generateSuperscalarHash(SuperscalarProgram(&programs)[N])
{
	alwaysFlushWholeAllocation = true;

	if (!allocatedSize) {
		allocate(CodeSize + CalcDatasetItemSize() + CalcDatasetItemPairSize());
	}
#ifdef XMRIG_SECURE_JIT
	else {
		enableWriting();
	}
#endif

	uint32_t codePos = CodeSize;

	uint8_t* p1 = (uint8_t*)randomx_calc_dataset_item_aarch64;
	uint8_t* p2 = (uint8_t*)randomx_calc_dataset_item_aarch64_prefetch;
	memcpy(code + codePos, p1, p2 - p1);
	codePos += p2 - p1;

	num32bitLiterals = 64;
	constexpr uint32_t tmp_reg = 12;

	for (size_t i = 0; i < RandomX_ConfigurationBase::CacheAccesses; ++i)
	{
		// and x11, x10, CacheSize / CacheLineSize - 1
		emit32(0x92400000 | 11 | (10 << 5) | ((RandomX_CurrentConfig.Log2_CacheSize - 1) << 10), code, codePos);

		p1 = ((uint8_t*)randomx_calc_dataset_item_aarch64_prefetch) + 4;
		p2 = (uint8_t*)randomx_calc_dataset_item_aarch64_mix;
		memcpy(code + codePos, p1, p2 - p1);
		codePos += p2 - p1;

		SuperscalarProgram& prog = programs[i];
		const size_t progSize = prog.getSize();

		uint32_t jmp_pos = codePos;
		codePos += 4;

		// Fill in literal pool
		for (size_t j = 0; j < progSize; ++j)
		{
			const Instruction& instr = prog(j);
			if (static_cast<SuperscalarInstructionType>(instr.opcode) == randomx::SuperscalarInstructionType::IMUL_RCP)
				emit64(randomx_reciprocal(instr.getImm32()), code, codePos);
		}

		// Jump over literal pool
		uint32_t literal_pos = jmp_pos;
		emit32(ARMV8A::B | ((codePos - jmp_pos) / 4), code, literal_pos);

		for (size_t j = 0; j < progSize; ++j)
		{
			const Instruction& instr = prog(j);
			const uint32_t src = instr.src;
			const uint32_t dst = instr.dst;

			switch (static_cast<SuperscalarInstructionType>(instr.opcode))
			{
			case randomx::SuperscalarInstructionType::ISUB_R:
				emit32(ARMV8A::SUB | dst | (dst << 5) | (src << 16), code, codePos);
				break;
			case randomx::SuperscalarInstructionType::IXOR_R:
				emit32(ARMV8A::EOR | dst | (dst << 5) | (src << 16), code, codePos);
				break;
			case randomx::SuperscalarInstructionType::IADD_RS:
				emit32(ARMV8A::ADD | dst | (dst << 5) | (instr.getModShift() << 10) | (src << 16), code, codePos);
				break;
			case randomx::SuperscalarInstructionType::IMUL_R:
				emit32(ARMV8A::MUL | dst | (dst << 5) | (src << 16), code, codePos);
				break;
			case randomx::SuperscalarInstructionType::IROR_C:
				emit32(ARMV8A::ROR_IMM | dst | (dst << 5) | ((instr.getImm32() & 63) << 10) | (dst << 16), code, codePos);
				break;
			case randomx::SuperscalarInstructionType::IADD_C7:
			case randomx::SuperscalarInstructionType::IADD_C8:
			case randomx::SuperscalarInstructionType::IADD_C9:
				emitAddImmediate(dst, dst, instr.getImm32(), code, codePos);
				break;
			case randomx::SuperscalarInstructionType::IXOR_C7:
			case randomx::SuperscalarInstructionType::IXOR_C8:
			case randomx::SuperscalarInstructionType::IXOR_C9:
				emitMovImmediate(tmp_reg, instr.getImm32(), code, codePos);
				emit32(ARMV8A::EOR | dst | (dst << 5) | (tmp_reg << 16), code, codePos);
				break;
			case randomx::SuperscalarInstructionType::IMULH_R:
				emit32(ARMV8A::UMULH | dst | (dst << 5) | (src << 16), code, codePos);
				break;
			case randomx::SuperscalarInstructionType::ISMULH_R:
				emit32(ARMV8A::SMULH | dst | (dst << 5) | (src << 16), code, codePos);
				break;
			case randomx::SuperscalarInstructionType::IMUL_RCP:
				{
					int32_t offset = (literal_pos - codePos) / 4;
					offset &= (1 << 19) - 1;
					literal_pos += 8;

					// ldr tmp_reg, reciprocal
					emit32(ARMV8A::LDR_LITERAL | tmp_reg | (offset << 5), code, codePos);

					// mul dst, dst, tmp_reg
					emit32(ARMV8A::MUL | dst | (dst << 5) | (tmp_reg << 16), code, codePos);
				}
				break;
			default:
				break;
			}
		}

		p1 = (uint8_t*)randomx_calc_dataset_item_aarch64_mix;
		p2 = (uint8_t*)randomx_calc_dataset_item_aarch64_store_result;
		memcpy(code + codePos, p1, p2 - p1);
		codePos += p2 - p1;

		// Update registerValue
		emit32(ARMV8A::MOV_REG | 10 | (prog.getAddressRegister() << 16), code, codePos);
	}

	p1 = (uint8_t*)randomx_calc_dataset_item_aarch64_store_result;
	p2 = (uint8_t*)randomx_calc_dataset_item_aarch64_end;
	memcpy(code + codePos, p1, p2 - p1);
	codePos += p2 - p1;

	generateDatasetItemPair(programs, codePos);

#	ifndef XMRIG_SECURE_JIT
	flushInstructionCache();
#	endif
}

template void JitCompilerA64::generateSuperscalarHash(SuperscalarProgram(&programs)[RANDOMX_CACHE_MAX_ACCESSES]);

DatasetInitFunc* JitCompilerA64::getDatasetInitFunc() const
{
#	ifdef XMRIG_SECURE_JIT
	enableExecution();
#	endif

	return (DatasetInitFunc*)(code + pairDatasetInitOffset);
}

size_t JitCompilerA64::getCodeSize()
{
	return CodeSize;
}

void JitCompilerA64::enableWriting() const
{
	xmrig::VirtualMemory::protectRW(code, allocatedSize);
}

void JitCompilerA64::enableExecution() const
{
	if (xmrig::VirtualMemory::protectRX(code, allocatedSize, false)) {
		flushInstructionCache();
	}
}


void JitCompilerA64::flushInstructionCache() const
{
	const size_t reservedLiteralsBegin = ImulRcpLiteralsEnd - 12 * sizeof(uint64_t);
	const size_t suffixBegin = literalPos < reservedLiteralsBegin ? literalPos : reservedLiteralsBegin;
	if (initialCacheFlushDone && !alwaysFlushWholeAllocation &&
		allocatedSize == CodeSize && generatedProgramEnd >= PrologueSize &&
		generatedProgramEnd < suffixBegin && suffixBegin >= PrologueSize &&
		suffixBegin <= allocatedSize && literalPos <= ImulRcpLiteralsEnd) {
		xmrig::VirtualMemory::flushInstructionCache(code, generatedProgramEnd);
		xmrig::VirtualMemory::flushInstructionCache(code + suffixBegin, allocatedSize - suffixBegin);
	}
	else {
		xmrig::VirtualMemory::flushInstructionCache(code, allocatedSize);
		initialCacheFlushDone = true;
	}
}


void JitCompilerA64::allocate(size_t size)
{
	if (hugePages) {
		size = xmrig::VirtualMemory::align(size);
	}

	code = static_cast<uint8_t*>(allocExecutableMemory(size, hugePages));
	allocatedSize = size;

	initialCacheFlushDone = false;
	generatedProgramEnd = 0;

	memcpy(code, reinterpret_cast<const void *>(randomx_program_aarch64), CodeSize);
}


void JitCompilerA64::emitMovImmediate(uint32_t dst, uint32_t imm, uint8_t* code, uint32_t& codePos)
{
	uint32_t k = codePos;

	// 196606 different values can be encoded with a single instruction, the rest requires smov/umov load, or movn/movz+movk pair
	if (imm < (1 << 16))
	{
		// Sign-extended 64-bit value: 0x000000000000xxxx
		// movz tmp_reg, imm32 (16 low bits)
		emit32(ARMV8A::MOVZ | dst | (imm << 5), code, k);
	}
	else if ((imm >> 16) == 0xFFFF) {
		// Sign-extended 64-bit value: 0xFFFFFFFFFFFFxxxx
		// movn tmp_reg, ~imm32 (16 low bits)
		emit32(ARMV8A::MOVN | dst | ((~imm & 0xFFFF) << 5), code, k);
	}
	else if (((imm & 0xFFFF) == 0xFFFF) && (static_cast<int32_t>(imm) < 0)) {
		// Sign-extended 64-bit value: 0xFFFFFFFFxxxxFFFF
		// movn tmp_reg, ~imm32 (16 high bits)
		emit32(ARMV8A::MOVN | dst | (1 << 21) | ((~imm >> 16) << 5), code, k);
	}
	else if (((imm & 0xFFFF) == 0) && (static_cast<int32_t>(imm) >= 0)) {
		// Sign-extended 64-bit value: 0x00000000xxxx0000
		// movz tmp_reg, imm32 (16 high bits)
		emit32(ARMV8A::MOVZ | dst | (1 << 21) | ((imm >> 16) << 5), code, k);
	}
	else
	{
		// Full sign-extended 64-bit value: 0x00000000xxxxxxxx or 0xFFFFFFFFxxxxxxxx
		if (num32bitLiterals < 64)
		{
			if (static_cast<int32_t>(imm) < 0)
			{
				// smov dst, vN.s[M]
				emit32(0x4E042C00 | dst | ((num32bitLiterals / 4) << 5) | ((num32bitLiterals % 4) << 19), code, k);
			}
			else
			{
				// umov dst, vN.s[M]
				emit32(0x0E043C00 | dst | ((num32bitLiterals / 4) << 5) | ((num32bitLiterals % 4) << 19), code, k);
			}

			((uint32_t*)(code + ImulRcpLiteralsEnd))[num32bitLiterals] = imm;
			++num32bitLiterals;
		}
		else
		{
			if (static_cast<int32_t>(imm) < 0)
			{
				// movn tmp_reg, ~imm32 (16 high bits)
				emit32(ARMV8A::MOVN | dst | (1 << 21) | ((~imm >> 16) << 5), code, k);
			}
			else
			{
				// movz tmp_reg, imm32 (16 high bits)
				emit32(ARMV8A::MOVZ | dst | (1 << 21) | ((imm >> 16) << 5), code, k);
			}

			// movk tmp_reg, imm32 (16 low bits)
			emit32(ARMV8A::MOVK | dst | ((imm & 0xFFFF) << 5), code, k);
		}
	}

	codePos = k;
}

void JitCompilerA64::emitAddImmediate(uint32_t dst, uint32_t src, uint32_t imm, uint8_t* code, uint32_t& codePos)
{
	uint32_t k = codePos;

	if (imm == 0) {
		if (dst != src) {
			emit32(ARMV8A::MOV_REG | dst | (src << 16), code, k);
		}

		codePos = k;
		return;
	}

	const int32_t simm = static_cast<int32_t>(imm);

	uint32_t mag, opLo, opHi;

	if (simm > 0) {
		mag  = imm;
		opLo = ARMV8A::ADD_IMM_LO;
		opHi = ARMV8A::ADD_IMM_HI;
	} else {
		mag  = static_cast<uint32_t>(-static_cast<int64_t>(simm));
		opLo = ARMV8A::SUB_IMM_LO;
		opHi = ARMV8A::SUB_IMM_HI;
	}

	if (mag < (1u << 24)) {
		const uint32_t lo = mag & ((1u << 12) - 1);
		const uint32_t hi = mag >> 12;

		if (lo && hi && dst != src && mag < (1u << 16)) {
			emit32(ARMV8A::MOVZ | dst | (mag << 5), code, k);
			emit32((simm < 0 ? ARMV8A::SUB : ARMV8A::ADD) | dst | (src << 5) | (dst << 16), code, k);
		} else if (lo && hi) {
			emit32(opLo | dst | (src << 5) | (lo << 10), code, k);
			emit32(opHi | dst | (dst << 5) | (hi << 10), code, k);
		} else if (lo) {
			emit32(opLo | dst | (src << 5) | (lo << 10), code, k);
		} else {
			emit32(opHi | dst | (src << 5) | (hi << 10), code, k);
		}
	}
	else
	{
		constexpr uint32_t tmp_reg = 20;
		emitMovImmediate(tmp_reg, imm, code, k);

		// add dst, src, tmp_reg
		emit32(ARMV8A::ADD | dst | (src << 5) | (tmp_reg << 16), code, k);
	}

	codePos = k;
}

static inline uint32_t scratchpadOffset(uint32_t imm, uint32_t size)
{
	// The address mask makes offset and offset - size equivalent.
	const uint32_t offset = imm & (size - 1);
	return offset < size / 2 ? offset : offset - size;
}

template<uint32_t tmp_reg>
void JitCompilerA64::emitMemLoad(uint32_t dst, uint32_t src, Instruction& instr, uint8_t* code, uint32_t& codePos)
{
	uint32_t k = codePos;

	uint32_t imm = instr.getImm32();

	if (src != dst)
	{
		imm = scratchpadOffset(imm, instr.getModMem() ? RandomX_CurrentConfig.ScratchpadL1_Size : RandomX_CurrentConfig.ScratchpadL2_Size);
		uint32_t t = 0x927d0000 | tmp_reg | (tmp_reg << 5);
		if (imm)
			emitAddImmediate(tmp_reg, src, imm, code, k);
		else
			t = 0x927d0000 | tmp_reg | (src << 5);

		const uint32_t andInstrL1 = t | ((RandomX_CurrentConfig.Log2_ScratchpadL1 - 4) << 10);
		const uint32_t andInstrL2 = t | ((RandomX_CurrentConfig.Log2_ScratchpadL2 - 4) << 10);

		emit32(instr.getModMem() ? andInstrL1 : andInstrL2, code, k);

		// ldr tmp_reg, [x2, tmp_reg]
		emit32(0xf8606840 | tmp_reg | (tmp_reg << 16), code, k);
	}
	else
	{
		imm = (imm & ScratchpadL3Mask) >> 3;
		if (imm < 4096) {
			// ldr tmp_reg, [x2, #imm*8]
			emit32(0xf9400040 | tmp_reg | (imm << 10), code, k);
		}
		else
		{
			emitMovImmediate(tmp_reg, imm, code, k);

			// ldr tmp_reg, [x2, tmp_reg, lsl 3]
			emit32(0xf8607840 | tmp_reg | (tmp_reg << 16), code, k);
		}
	}

	codePos = k;
}

template<uint32_t tmp_reg_fp>
void JitCompilerA64::emitMemLoadFP(uint32_t src, Instruction& instr, uint8_t* code, uint32_t& codePos)
{
	uint32_t k = codePos;

	uint32_t imm = instr.getImm32();
	constexpr uint32_t tmp_reg = 19;

	imm = scratchpadOffset(imm, instr.getModMem() ? RandomX_CurrentConfig.ScratchpadL1_Size : RandomX_CurrentConfig.ScratchpadL2_Size);
	uint32_t t = 0x927d0000 | tmp_reg | (tmp_reg << 5);
	if (imm)
		emitAddImmediate(tmp_reg, src, imm, code, k);
	else
		t = 0x927d0000 | tmp_reg | (src << 5);

	const uint32_t andInstrL1 = t | ((RandomX_CurrentConfig.Log2_ScratchpadL1 - 4) << 10);
	const uint32_t andInstrL2 = t | ((RandomX_CurrentConfig.Log2_ScratchpadL2 - 4) << 10);

	emit32(instr.getModMem() ? andInstrL1 : andInstrL2, code, k);

	// SXTL consumes two 32-bit integers from the low half of the vector.
	emit32(0xfc606800 | tmp_reg_fp | (2 << 5) | (tmp_reg << 16), code, k);

	// sxtl.2d	tmp_reg_fp, tmp_reg_fp
	emit32(0x0f20a400 | tmp_reg_fp | (tmp_reg_fp << 5), code, k);

	// scvtf tmp_reg_fp.2d, tmp_reg_fp.2d
	emit32(0x4E61D800 | tmp_reg_fp | (tmp_reg_fp << 5), code, k);

	codePos = k;
}

void JitCompilerA64::h_IADD_RS(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];
	const uint32_t shift = instr.getModShift();

	// add dst, src << shift
	emit32(ARMV8A::ADD | dst | (dst << 5) | (shift << 10) | (src << 16), code, k);

	if (instr.dst == RegisterNeedsDisplacement)
		emitAddImmediate(dst, dst, instr.getImm32(), code, k);

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_IADD_M(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	constexpr uint32_t tmp_reg = 20;
	emitMemLoad<tmp_reg>(dst, src, instr, code, k);

	// add dst, dst, tmp_reg
	emit32(ARMV8A::ADD | dst | (dst << 5) | (tmp_reg << 16), code, k);

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_ISUB_R(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	if (src != dst)
	{
		// sub dst, dst, src
		emit32(ARMV8A::SUB | dst | (dst << 5) | (src << 16), code, k);
	}
	else
	{
		const uint32_t imm = instr.getImm32();

		if (imm == 0x80000000ul) {
			constexpr uint32_t tmp_reg = 20;
			emit32(ARMV8A::MOVZ | tmp_reg | (1u << 21) | (0x8000u << 5), code, k);
			emit32(ARMV8A::ADD | dst | (dst << 5) | (tmp_reg << 16), code, k);
		}
		else {
			emitAddImmediate(dst, dst, -instr.getImm32(), code, k);
		}
	}

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_ISUB_M(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	constexpr uint32_t tmp_reg = 20;
	emitMemLoad<tmp_reg>(dst, src, instr, code, k);

	// sub dst, dst, tmp_reg
	emit32(ARMV8A::SUB | dst | (dst << 5) | (tmp_reg << 16), code, k);

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_IMUL_R(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	if (src == dst)
	{
		src = 20;
		emitMovImmediate(src, instr.getImm32(), code, k);
	}

	// mul dst, dst, src
	emit32(ARMV8A::MUL | dst | (dst << 5) | (src << 16), code, k);

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_IMUL_M(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	constexpr uint32_t tmp_reg = 20;
	emitMemLoad<tmp_reg>(dst, src, instr, code, k);

	// mul dst, dst, tmp_reg
	emit32(ARMV8A::MUL | dst | (dst << 5) | (tmp_reg << 16), code, k);

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_IMULH_R(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	// umulh dst, dst, src
	emit32(ARMV8A::UMULH | dst | (dst << 5) | (src << 16), code, k);

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_IMULH_M(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	constexpr uint32_t tmp_reg = 20;
	emitMemLoad<tmp_reg>(dst, src, instr, code, k);

	// umulh dst, dst, tmp_reg
	emit32(ARMV8A::UMULH | dst | (dst << 5) | (tmp_reg << 16), code, k);

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_ISMULH_R(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	// smulh dst, dst, src
	emit32(ARMV8A::SMULH | dst | (dst << 5) | (src << 16), code, k);

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_ISMULH_M(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	constexpr uint32_t tmp_reg = 20;
	emitMemLoad<tmp_reg>(dst, src, instr, code, k);

	// smulh dst, dst, tmp_reg
	emit32(ARMV8A::SMULH | dst | (dst << 5) | (tmp_reg << 16), code, k);

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_IMUL_RCP(Instruction& instr, uint32_t& codePos)
{
	const uint64_t divisor = instr.getImm32();
	if (isZeroOrPowerOf2(divisor))
		return;

	uint32_t k = codePos;

	constexpr uint32_t tmp_reg = 20;
	const uint32_t dst = IntRegMap[instr.dst];

	constexpr uint64_t N = 1ULL << 63;
	const uint64_t q = N / divisor;
	const uint64_t r = N % divisor;
#ifdef __GNUC__
	const uint64_t shift = 64 - __builtin_clzll(divisor);
#else
	uint64_t shift = 32;
	for (uint64_t k = 1U << 31; (k & divisor) == 0; k >>= 1)
		--shift;
#endif

	const uint32_t literal_id = (ImulRcpLiteralsEnd - literalPos) / sizeof(uint64_t);

	literalPos -= sizeof(uint64_t);
	*(uint64_t*)(code + literalPos) = (q << shift) + ((r << shift) / divisor);

	if (literal_id < 12)
	{
		static constexpr uint32_t literal_regs[12] = { 30 << 16, 29 << 16, 28 << 16, 27 << 16, 26 << 16, 25 << 16, 24 << 16, 23 << 16, 22 << 16, 21 << 16, 11 << 16, 0 };

		uint32_t reg = literal_regs[literal_id];
#ifdef XMRIG_ARM64_RX_PAIR
		constexpr uint32_t framePointerReg = 29;
		constexpr uint32_t spMixReg = 10;
		if (paired && reg == (framePointerReg << 16)) {
			reg = spMixReg << 16;
		}
#endif
		// mul dst, dst, literal_reg
		emit32(ARMV8A::MUL | dst | (dst << 5) | reg, code, k);
	}
	else
	{
		// ldr tmp_reg, reciprocal
		const uint32_t offset = (literalPos - k) / 4;
		emit32(ARMV8A::LDR_LITERAL | tmp_reg | (offset << 5), code, k);

		// mul dst, dst, tmp_reg
		emit32(ARMV8A::MUL | dst | (dst << 5) | (tmp_reg << 16), code, k);
	}

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_INEG_R(Instruction& instr, uint32_t& codePos)
{
	const uint32_t dst = IntRegMap[instr.dst];

	// sub dst, xzr, dst
	emit32(ARMV8A::SUB | dst | (31 << 5) | (dst << 16), code, codePos);

	reg_changed_offset[instr.dst] = codePos;
}

void JitCompilerA64::h_IXOR_R(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	if (src == dst)
	{
		src = 20;
		emitMovImmediate(src, instr.getImm32(), code, k);
	}

	// eor dst, dst, src
	emit32(ARMV8A::EOR | dst | (dst << 5) | (src << 16), code, k);

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_IXOR_M(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	constexpr uint32_t tmp_reg = 20;
	emitMemLoad<tmp_reg>(dst, src, instr, code, k);

	// eor dst, dst, tmp_reg
	emit32(ARMV8A::EOR | dst | (dst << 5) | (tmp_reg << 16), code, k);

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_IROR_R(Instruction& instr, uint32_t& codePos)
{
	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	if (src != dst)
	{
		// ror dst, dst, src
		emit32(ARMV8A::ROR | dst | (dst << 5) | (src << 16), code, codePos);
	}
	else
	{
		// ror dst, dst, imm
		if ((instr.getImm32() & 63))
			emit32(ARMV8A::ROR_IMM | dst | (dst << 5) | ((instr.getImm32() & 63) << 10) | (dst << 16), code, codePos);
	}

	reg_changed_offset[instr.dst] = codePos;
}

void JitCompilerA64::h_IROL_R(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	if (src != dst)
	{
		constexpr uint32_t tmp_reg = 20;

		// sub tmp_reg, xzr, src
		emit32(ARMV8A::SUB | tmp_reg | (31 << 5) | (src << 16), code, k);

		// ror dst, dst, tmp_reg
		emit32(ARMV8A::ROR | dst | (dst << 5) | (tmp_reg << 16), code, k);
	}
	else
	{
		// ror dst, dst, imm
		if ((instr.getImm32() & 63))
			emit32(ARMV8A::ROR_IMM | dst | (dst << 5) | ((-instr.getImm32() & 63) << 10) | (dst << 16), code, k);
	}

	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_ISWAP_R(Instruction& instr, uint32_t& codePos)
{
	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];

	if (src == dst)
		return;

	uint32_t k = codePos;

	constexpr uint32_t tmp_reg = 20;
	emit32(ARMV8A::MOV_REG | tmp_reg | (dst << 16), code, k);
	emit32(ARMV8A::MOV_REG | dst | (src << 16), code, k);
	emit32(ARMV8A::MOV_REG | src | (tmp_reg << 16), code, k);

	reg_changed_offset[instr.src] = k;
	reg_changed_offset[instr.dst] = k;
	codePos = k;
}

void JitCompilerA64::h_FSWAP_R(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t dst = instr.dst + 16;

	// ext	dst.16b, dst.16b, dst.16b, #0x8
	emit32(0x6e004000 | dst | (dst << 5) | (dst << 16), code, k);

	codePos = k;
}

void JitCompilerA64::h_FADD_R(Instruction& instr, uint32_t& codePos)
{
	const uint32_t src = (instr.src % 4) + 24;
	const uint32_t dst = (instr.dst % 4) + 16;

	emit32(ARMV8A::FADD | dst | (dst << 5) | (src << 16), code, codePos);
}

void JitCompilerA64::h_FADD_M(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = (instr.dst % 4) + 16;

	constexpr uint32_t tmp_reg_fp = 28;
	emitMemLoadFP<tmp_reg_fp>(src, instr, code, k);

	emit32(ARMV8A::FADD | dst | (dst << 5) | (tmp_reg_fp << 16), code, k);

	codePos = k;
}

void JitCompilerA64::h_FSUB_R(Instruction& instr, uint32_t& codePos)
{
	const uint32_t src = (instr.src % 4) + 24;
	const uint32_t dst = (instr.dst % 4) + 16;

	emit32(ARMV8A::FSUB | dst | (dst << 5) | (src << 16), code, codePos);
}

void JitCompilerA64::h_FSUB_M(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = (instr.dst % 4) + 16;

	constexpr uint32_t tmp_reg_fp = 28;
	emitMemLoadFP<tmp_reg_fp>(src, instr, code, k);

	emit32(ARMV8A::FSUB | dst | (dst << 5) | (tmp_reg_fp << 16), code, k);

	codePos = k;
}

void JitCompilerA64::h_FSCAL_R(Instruction& instr, uint32_t& codePos)
{
	const uint32_t dst = (instr.dst % 4) + 16;

	emit32(ARMV8A::FEOR | dst | (dst << 5) | (31 << 16), code, codePos);
}

void JitCompilerA64::h_FMUL_R(Instruction& instr, uint32_t& codePos)
{
	const uint32_t src = (instr.src % 4) + 24;
	const uint32_t dst = (instr.dst % 4) + 20;

	emit32(ARMV8A::FMUL | dst | (dst << 5) | (src << 16), code, codePos);
}

void JitCompilerA64::h_FDIV_M(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = (instr.dst % 4) + 20;

	constexpr uint32_t tmp_reg_fp = 28;
	emitMemLoadFP<tmp_reg_fp>(src, instr, code, k);

	// bif tmp_reg_fp, or_mask_reg, and_mask_reg
	emit32(0x6EE01C00 | tmp_reg_fp | (30 << 5) | (29 << 16), code, k);

	emit32(ARMV8A::FDIV | dst | (dst << 5) | (tmp_reg_fp << 16), code, k);

	codePos = k;
}

void JitCompilerA64::h_FSQRT_R(Instruction& instr, uint32_t& codePos)
{
	const uint32_t dst = (instr.dst % 4) + 20;

	emit32(ARMV8A::FSQRT | dst | (dst << 5), code, codePos);
}

void JitCompilerA64::h_CBRANCH(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t dst = IntRegMap[instr.dst];
	const uint32_t modCond = instr.getModCond();
	const uint32_t shift = modCond + RandomX_ConfigurationBase::JumpOffset;
	const uint32_t imm = (instr.getImm32() | (1U << shift)) & ~(1U << (shift - 1));

	emitAddImmediate(dst, dst, imm, code, k);

	// tst dst, mask
	emit32((0xF2781C1F - (modCond << 16)) | (dst << 5), code, k);

	int32_t offset = reg_changed_offset[instr.dst];
	offset = ((offset - k) >> 2) & ((1 << 19) - 1);

	// beq target
	emit32(0x54000000 | (offset << 5), code, k);

	for (uint32_t i = 0; i < RegistersCount; ++i)
		reg_changed_offset[i] = k;

	codePos = k;
}

void JitCompilerA64::h_CFROUND(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];

	constexpr uint32_t tmp_reg = 20;
	constexpr uint32_t fpcr_tmp_reg = 8;

	if (RandomX_CurrentConfig.Tweak_V2_CFROUND) {
		const uint32_t immr = (62 - instr.getImm32()) & 63;

		// tst src, ROR(60, -(instr.getImm32() & 63))
		emit32(0xF2400C1F | (immr << 16) | (src << 5), code, k);

		// bne next
		emit32(0x540000A1, code, k);
	}

	// ror tmp_reg, src, imm
	emit32(ARMV8A::ROR_IMM | tmp_reg | (src << 5) | ((instr.getImm32() & 63) << 10) | (src << 16), code, k);

	// bfi fpcr_tmp_reg, tmp_reg, 40, 2
	emit32(0xB3580400 | fpcr_tmp_reg | (tmp_reg << 5), code, k);

	// rbit tmp_reg, fpcr_tmp_reg
	emit32(0xDAC00000 | tmp_reg | (fpcr_tmp_reg << 5), code, k);

	// msr fpcr, tmp_reg
	emit32(0xD51B4400 | tmp_reg, code, k);

	codePos = k;
}

void JitCompilerA64::h_ISTORE(Instruction& instr, uint32_t& codePos)
{
	uint32_t k = codePos;

	const uint32_t src = IntRegMap[instr.src];
	const uint32_t dst = IntRegMap[instr.dst];
	constexpr uint32_t tmp_reg = 20;

	uint32_t imm = instr.getImm32();

	if (instr.getModCond() < StoreL3Condition)
		imm = scratchpadOffset(imm, instr.getModMem() ? RandomX_CurrentConfig.ScratchpadL1_Size : RandomX_CurrentConfig.ScratchpadL2_Size);
	else
		imm = scratchpadOffset(imm, RandomX_CurrentConfig.ScratchpadL3_Size);

	uint32_t t = 0x927d0000 | tmp_reg | (tmp_reg << 5);
	if (imm)
		emitAddImmediate(tmp_reg, dst, imm, code, k);
	else
		t = 0x927d0000 | tmp_reg | (dst << 5);

	const uint32_t andInstrL1 = t | ((RandomX_CurrentConfig.Log2_ScratchpadL1 - 4) << 10);
	const uint32_t andInstrL2 = t | ((RandomX_CurrentConfig.Log2_ScratchpadL2 - 4) << 10);
	const uint32_t andInstrL3 = t | ((RandomX_CurrentConfig.Log2_ScratchpadL3 - 4) << 10);

	emit32((instr.getModCond() < StoreL3Condition) ? (instr.getModMem() ? andInstrL1 : andInstrL2) : andInstrL3, code, k);

	// str src, [x2, tmp_reg]
	emit32(0xF8206840 | src | (tmp_reg << 16), code, k);

	codePos = k;
}

void JitCompilerA64::h_NOP(Instruction& instr, uint32_t& codePos)
{
}

InstructionGeneratorA64 JitCompilerA64::engine[256] = {};

}

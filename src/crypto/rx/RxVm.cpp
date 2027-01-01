/* XMRig
 * Copyright (c) 2018-2019 tevador     <tevador@gmail.com>
 * Copyright (c) 2018-2027 SChernykh   <https://github.com/SChernykh>
 * Copyright (c) 2016-2027 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */


#include "crypto/randomx/randomx.h"
#include "backend/cpu/Cpu.h"
#include "crypto/rx/RxCache.h"
#include "crypto/rx/RxDataset.h"
#include "crypto/rx/RxVm.h"


randomx_vm *xmrig::RxVm::create(RxDataset *dataset, uint8_t *scratchpad, bool softAes, const Assembly &assembly, uint32_t node, randomx_vm_buf* buf)
{
    int flags = 0;

    // On RISC-V, force software AES path even if CPU reports AES capability.
    // The RandomX portable intrinsics will throw at runtime when HAVE_AES is not defined
    // for this architecture. Until native AES intrinsics are wired for RISC-V, avoid
    // setting HARD_AES to prevent "Platform doesn't support hardware AES" aborts.
#   ifndef XMRIG_RISCV
    if (!softAes) {
       flags |= RANDOMX_FLAG_HARD_AES;
    }
#   else
    (void)softAes; // unused on RISC-V to force soft AES
#   endif

    if (dataset->get()) {
        flags |= RANDOMX_FLAG_FULL_MEM;
    }

    if (!dataset->cache() || dataset->cache()->isJIT()) {
        flags |= RANDOMX_FLAG_JIT;
    }

#   ifdef XMRIG_FEATURE_ASM_AMD
    const auto asmId = assembly == Assembly::AUTO ? Cpu::info()->assembly() : assembly.id();
    if ((asmId == Assembly::RYZEN) || (asmId == Assembly::BULLDOZER)) {
        flags |= RANDOMX_FLAG_AMD;
    }
#   endif

    return randomx_create_vm(static_cast<randomx_flags>(flags), !dataset->get() ? dataset->cache()->get() : nullptr, dataset->get(), scratchpad, node, buf);
}


void xmrig::RxVm::destroy(randomx_vm* vm)
{
    if (vm) {
        randomx_destroy_vm(vm);
    }
}

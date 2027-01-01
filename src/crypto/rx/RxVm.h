/* XMRig
 * Copyright (c) 2018-2019 tevador     <tevador@gmail.com>
 * Copyright (c) 2018-2027 SChernykh   <https://github.com/SChernykh>
 * Copyright (c) 2016-2027 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef XMRIG_RX_VM_H
#define XMRIG_RX_VM_H


#include <cstdint>


class randomx_vm;
struct randomx_vm_buf;


namespace xmrig
{


class Assembly;
class RxDataset;


class RxVm
{
public:
    static randomx_vm *create(RxDataset *dataset, uint8_t *scratchpad, bool softAes, const Assembly &assembly, uint32_t node, randomx_vm_buf* buf = nullptr);
    static void destroy(randomx_vm *vm);
};


} /* namespace xmrig */


#endif /* XMRIG_RX_VM_H */

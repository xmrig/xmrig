/* XMRig
 * Copyright (c) 2018      Lee Clagett <https://github.com/vtnerd>
 * Copyright (c) 2018-2019 tevador     <tevador@gmail.com>
 * Copyright (c) 2018-2023 SChernykh   <https://github.com/SChernykh>
 * Copyright (c) 2016-2023 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
 *
 *   This program is free software: you can redistribute it and/or modify
 *   it under the terms of the GNU General Public License as published by
 *   the Free Software Foundation, either version 3 of the License, or
 *   (at your option) any later version.
 *
 *   This program is distributed in the hope that it will be useful,
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *   GNU General Public License for more details.
 *
 *   You should have received a copy of the GNU General Public License
 *   along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

#include "crypto/common/VirtualMemory.h"
#include "backend/cpu/Cpu.h"
#include "base/io/log/Log.h"


#include <hwloc.h>


#ifdef __linux__
#include <cstdio>
#include <unistd.h>
#endif


namespace xmrig {


// Returns the closest NUMA node with local memory for a CPU that belongs to a memoryless node (for example, when not all memory channels are populated).
// hwloc doesn't report memoryless nodes, so their distances have to be read directly from sysfs.
static hwloc_obj_t closestNodeWithMemory(int64_t cpu)
{
    hwloc_obj_t best = nullptr;

#   ifdef __linux__
    constexpr unsigned kMaxNodes = 1024;

    char path[128];
    unsigned cpuNode = 0;

    for (; cpuNode < kMaxNodes; ++cpuNode) {
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%" PRId64 "/node%u", cpu, cpuNode);
        if (access(path, F_OK) == 0) {
            break;
        }
    }

    if (cpuNode == kMaxNodes) {
        return nullptr;
    }

    snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/distance", cpuNode);

    FILE *fp = fopen(path, "r");
    if (!fp) {
        return nullptr;
    }

    unsigned bestDistance = 0;
    unsigned distance     = 0;

    // The file has one value per online node, in ascending order of node IDs
    for (unsigned node = 0; node < kMaxNodes; ++node) {
        snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", node);
        if (access(path, F_OK) != 0) {
            continue;
        }

        if (fscanf(fp, "%u", &distance) != 1) {
            break;
        }

        auto obj = hwloc_get_numanode_obj_by_os_index(Cpu::info()->topology(), node);
        if (obj && (!best || distance < bestDistance)) {
            best         = obj;
            bestDistance = distance;
        }
    }

    fclose(fp);
#   endif

    return best;
}


} // namespace xmrig


uint32_t xmrig::VirtualMemory::bindToNUMANode(int64_t affinity)
{
    if (affinity < 0 || Cpu::info()->nodes() < 2) {
        return 0;
    }

    auto pu = hwloc_get_pu_obj_by_os_index(Cpu::info()->topology(), static_cast<unsigned>(affinity));

    if (pu != nullptr && Cpu::info()->membind(pu->nodeset)) {
        return hwloc_bitmap_first(pu->nodeset);
    }

    auto node = pu ? closestNodeWithMemory(affinity) : nullptr;

    if (node == nullptr || !Cpu::info()->membind(node->nodeset)) {
        LOG_WARN("CPU #%02" PRId64 " warning: \"can't bind memory\"", affinity);

        return 0;
    }

    return node->os_index;
}

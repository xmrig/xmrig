/* XMRig
 * Copyright 2010      Jeff Garzik <jgarzik@pobox.com>
 * Copyright 2012-2014 pooler      <pooler@litecoinpool.org>
 * Copyright 2014      Lucas Jones <https://github.com/lucasjones>
 * Copyright 2014-2016 Wolf9466    <https://github.com/OhGodAPet>
 * Copyright 2016      Jay D Dee   <jayddee246@gmail.com>
 * Copyright 2017-2018 XMR-Stak    <https://github.com/fireice-uk>, <https://github.com/psychocrypt>
 * Copyright 2018      Lee Clagett <https://github.com/vtnerd>
 * Copyright 2018-2026 SChernykh   <https://github.com/SChernykh>
 * Copyright 2016-2026 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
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

#ifndef XMRIG_CPULAUNCHDATA_H
#define XMRIG_CPULAUNCHDATA_H


#include "base/crypto/Algorithm.h"
#include "crypto/cn/CnHash.h"
#include "crypto/common/Assembly.h"
#include "crypto/common/Nonce.h"


#include <memory>
#include <vector>


#ifdef XMRIG_ARM64_RX_PAIR
#   include <mutex>
#endif


namespace xmrig {


class CpuConfig;
class CpuThread;
class Miner;


#ifdef XMRIG_ARM64_RX_PAIR
class RxJobProgress
{
public:
    bool addWorker(uint64_t sequence);
    bool finishWorker(uint64_t sequence);

private:
    std::mutex m_mutex;
    size_t m_workers    = 0;
    uint64_t m_sequence = 0;
};
#endif


class CpuLaunchData
{
public:
    using Affinities = std::shared_ptr<const std::vector<int64_t>>;

    CpuLaunchData(const Miner *miner, const Algorithm &algorithm, const CpuConfig &config, const CpuThread &thread, size_t threads, const Affinities &affinities);

    bool isEqual(const CpuLaunchData &other) const;
    CnHash::AlgoVariant av() const;

    inline constexpr static Nonce::Backend backend()            { return Nonce::CPU; }

    inline bool operator!=(const CpuLaunchData &other) const    { return !isEqual(other); }
    inline bool operator==(const CpuLaunchData &other) const    { return isEqual(other); }

    static const char *tag();

    const Algorithm algorithm;
    const Assembly assembly;
    const bool hugePages;
    const bool hwAES;
    const bool yield;
    const int priority;
    const int64_t affinity;
    const Miner *miner;
    const size_t threads;
    uint32_t intensity;
    const Affinities affinities;

#   ifdef XMRIG_ARM64_RX_PAIR
    std::shared_ptr<RxJobProgress> rxJob;
#   endif
};


} // namespace xmrig


#endif /* XMRIG_CPULAUNCHDATA_H */

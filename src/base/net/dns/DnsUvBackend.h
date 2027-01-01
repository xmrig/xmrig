/* XMRig
 * Copyright (c) 2018-2027 SChernykh   <https://github.com/SChernykh>
 * Copyright (c) 2016-2027 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include "base/kernel/interfaces/IDnsBackend.h"
#include "base/net/dns/DnsRecords.h"
#include "base/net/tools/Storage.h"

#include <deque>


using uv_getaddrinfo_t = struct uv_getaddrinfo_s;


namespace xmrig {


class DnsUvBackend : public IDnsBackend
{
public:
    XMRIG_DISABLE_COPY_MOVE(DnsUvBackend)

    DnsUvBackend();
    ~DnsUvBackend() override;

protected:
    void resolve(const String &host, const std::weak_ptr<IDnsListener> &listener, const DnsConfig &config) override;

private:
    bool resolve(int family);
    void notify();
    void onResolved(int status, addrinfo *res);

    static void onResolved(uv_getaddrinfo_t *req, int status, addrinfo *res);

    DnsRecords m_records;
    int m_ai_family         = 0;
    int m_family            = 0;
    int m_status            = 0;
    std::deque<std::weak_ptr<IDnsListener>> m_queue;
    std::shared_ptr<uv_getaddrinfo_t> m_req;
    String m_host;
    uint64_t m_ts           = 0;
    uintptr_t m_key;

    static Storage<DnsUvBackend>& getStorage();
    void releaseStorage();
};


} // namespace xmrig

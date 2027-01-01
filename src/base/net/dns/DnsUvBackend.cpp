/* XMRig
 * Copyright (c) 2018-2027 SChernykh   <https://github.com/SChernykh>
 * Copyright (c) 2016-2027 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include <uv.h>

#include "base/net/dns/DnsUvBackend.h"
#include "base/kernel/interfaces/IDnsListener.h"
#include "base/net/dns/DnsConfig.h"
#include "base/tools/Chrono.h"


namespace xmrig {


static Storage<DnsUvBackend> *storage = nullptr;


Storage<DnsUvBackend> &DnsUvBackend::getStorage()
{
    if (storage == nullptr) {
        storage = new Storage<DnsUvBackend>();
    }

    return *storage;
}


} // namespace xmrig


xmrig::DnsUvBackend::DnsUvBackend()
{
    m_key = getStorage().add(this);
}


xmrig::DnsUvBackend::~DnsUvBackend()
{
    assert(storage);

    storage->release(m_key);

    if (storage->isEmpty()) {
        delete storage;
        storage = nullptr;
    }
}


void xmrig::DnsUvBackend::resolve(const String &host, const std::weak_ptr<IDnsListener> &listener, const DnsConfig &config)
{
    m_queue.emplace_back(listener);

    if (m_req) {
        return;
    }

    if (!m_records.isEmpty() && Chrono::currentMSecsSinceEpoch() - m_ts <= config.ttl()) {
        return notify();
    }

    m_host      = host;
    m_ai_family = config.ai_family();

    if (!resolve(m_ai_family == AF_INET ? AF_INET : AF_UNSPEC)) {
        notify();
    }
}


bool xmrig::DnsUvBackend::resolve(int family)
{
    m_family = family;

    addrinfo hints{};
    hints.ai_family     = family;
    hints.ai_socktype   = SOCK_STREAM;
    hints.ai_protocol   = IPPROTO_TCP;

    m_req = std::make_shared<uv_getaddrinfo_t>();
    m_req->data = getStorage().ptr(m_key);

    m_status = uv_getaddrinfo(uv_default_loop(), m_req.get(), DnsUvBackend::onResolved, m_host.data(), nullptr, &hints);

    return m_status == 0;
}


void xmrig::DnsUvBackend::notify()
{
    const char *error = m_status < 0 ? uv_strerror(m_status) : nullptr;

    while (!m_queue.empty()) {
        auto listener = m_queue.front().lock();
        m_queue.pop_front();

        if (listener) {
            listener->onResolved(m_records, m_status, error);
        }
    }

    m_req.reset();
}


void xmrig::DnsUvBackend::onResolved(int status, addrinfo *res)
{
    m_status = status;
    m_ts     = Chrono::currentMSecsSinceEpoch();

    if (m_status == UV_EAI_NONAME && m_family != AF_INET && resolve(AF_INET)) { // https://github.com/xmrig/xmrig/issues/3700
        return;
    }

    if (m_status < 0) {
        return notify();
    }

    m_records = { res, m_ai_family };

    if (m_records.isEmpty()) {
        m_status = UV_EAI_NONAME;
    }

    notify();
}


void xmrig::DnsUvBackend::onResolved(uv_getaddrinfo_t *req, int status, addrinfo *res)
{
    auto *backend = getStorage().get(req->data);
    if (backend) {
        backend->onResolved(status, res);
    }

    uv_freeaddrinfo(res);
}

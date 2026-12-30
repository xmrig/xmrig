/* XMRig
 * Copyright (c) 2018-2026 SChernykh   <https://github.com/SChernykh>
 * Copyright (c) 2016-2026 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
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


#include "base/io/log/FileLogWriter.h"
#include "base/io/Env.h"


#include <algorithm>
#include <atomic>
#include <climits>
#include <mutex>
#include <string>
#include <uv.h>


struct xmrig::FileLogWriter::State
{
    ~State()
    {
        close();
    }


    bool save()
    {
        // Keep the file open, antivirus software may scan it again each time it is closed.
        if (file >= 0 && isRotated()) {
            close();
        }

        uv_fs_t req{};
        if (file < 0) {
            file = uv_fs_open(nullptr, &req, path.data(), O_CREAT | O_WRONLY | O_APPEND, 0644, nullptr);
            uv_fs_req_cleanup(&req);
        }

        if (file < 0) {
            return false;
        }

        size_t written = 0;
        while (written < buffer.size()) {
            const size_t size = std::min<size_t>(buffer.size() - written, INT_MAX);
            auto buf = uv_buf_init(&buffer[written], static_cast<unsigned int>(size));
            const int rc = uv_fs_write(nullptr, &req, file, &buf, 1, -1, nullptr);
            uv_fs_req_cleanup(&req);
            if (rc <= 0) {
                break;
            }

            written += static_cast<size_t>(rc);
        }

        if (uv_fs_fstat(nullptr, &req, file, nullptr) == 0) {
            pos = req.statbuf.st_size;
        }
        uv_fs_req_cleanup(&req);

        return written == buffer.size();
    }


    // The path leads to another file or nowhere after the log was renamed or removed.
    // Truncation needs no check, O_APPEND continues at the new end.
    bool isRotated() const
    {
        uv_fs_t opened{};
        uv_fs_t current{};

        const bool rotated = uv_fs_fstat(nullptr, &opened, file, nullptr) < 0 ||
                             uv_fs_stat(nullptr, &current, path.data(), nullptr) < 0 ||
                             opened.statbuf.st_ino != current.statbuf.st_ino ||
                             opened.statbuf.st_dev != current.statbuf.st_dev;

        uv_fs_req_cleanup(&opened);
        uv_fs_req_cleanup(&current);

        return rotated;
    }


    void close()
    {
        if (file < 0) {
            return;
        }

        uv_fs_t req{};
        uv_fs_close(nullptr, &req, file, nullptr);
        uv_fs_req_cleanup(&req);
        file = -1;
    }


    void flush()
    {
        if (busy) {
            return;
        }

        {
            std::lock_guard<std::mutex> lock(mutex);
            pending.swap(buffer);
        }

        // Only one batch may append at a time, even when the thread pool has multiple workers.
        if (!buffer.empty()) {
            busy = true;
            if (uv_queue_work(async.loop, &work, onWrite, onDone) == 0) {
                return;
            }

            busy = false;
            save();
            buffer.clear();
        }

        if (closing) {
            uv_close(reinterpret_cast<uv_handle_t *>(&async), [](uv_handle_t *handle) {
                delete static_cast<State *>(handle->data);
            });
        }
    }


    static void onWrite(uv_work_t *req)
    {
        static_cast<State *>(req->data)->save();
    }


    static void onDone(uv_work_t *req, int)
    {
        auto state = static_cast<State *>(req->data);
        state->busy = false;
        std::string().swap(state->buffer);
        state->flush();
    }


    bool busy    = false;
    bool closing = false;
    int file     = -1;
    std::atomic<int64_t> pos{0};
    std::mutex mutex;
    std::string buffer;
    std::string pending;
    String path;
    uv_async_t async{};
    uv_work_t work{};
};


xmrig::FileLogWriter::FileLogWriter() :
    m_state(new State)
{
    if (uv_async_init(uv_default_loop(), &m_state->async, [](uv_async_t *handle) {
        static_cast<State *>(handle->data)->flush();
    }) < 0) {
        delete m_state;
        m_state = nullptr;

        return;
    }

    m_state->async.data = m_state->work.data = m_state;
}


xmrig::FileLogWriter::FileLogWriter(const char *fileName) :
    FileLogWriter()
{
    open(fileName);
}


xmrig::FileLogWriter::~FileLogWriter()
{
    if (m_state) {
        m_state->closing = true;
        m_state->flush();
    }
}


bool xmrig::FileLogWriter::isOpen() const
{
    return m_state && !m_state->path.isEmpty();
}


int64_t xmrig::FileLogWriter::pos() const
{
    return m_state ? m_state->pos.load() : 0;
}


bool xmrig::FileLogWriter::open(const char *fileName)
{
    if (!m_state || !fileName || isOpen()) {
        return false;
    }

    m_state->path = Env::expand(fileName);
    if (!isOpen() || !m_state->save()) {
        m_state->path = nullptr;

        return false;
    }

    return true;
}


bool xmrig::FileLogWriter::write(const char *data, size_t size)
{
    return append(data, size, false);
}


bool xmrig::FileLogWriter::writeLine(const char *data, size_t size)
{
    return append(data, size, true);
}


bool xmrig::FileLogWriter::append(const char *data, size_t size, bool newline)
{
    if (!isOpen()) {
        return false;
    }

    std::lock_guard<std::mutex> lock(m_state->mutex);
    m_state->pending.append(data, size);
    if (newline) {
#       ifdef XMRIG_OS_WIN
        m_state->pending.append("\r\n");
#       else
        m_state->pending.push_back('\n');
#       endif
    }

    return uv_async_send(&m_state->async) == 0;
}

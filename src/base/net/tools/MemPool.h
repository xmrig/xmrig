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

#ifndef XMRIG_MEMPOOL_H
#define XMRIG_MEMPOOL_H


#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <list>
#include <vector>


namespace xmrig {


template<size_t CHUNK_SIZE, size_t INIT_SIZE>
class MemPool
{
public:
    MemPool() = default;


    constexpr size_t chunkSize() const  { return CHUNK_SIZE; }
    inline size_t freeSize() const      { return m_free.size() * CHUNK_SIZE; }
    inline size_t size() const          { return m_data.size() * CHUNK_SIZE * INIT_SIZE; }


    inline char *allocate()
    {
        if (m_free.empty()) {
            resize();
        }

        char *ptr = m_free.back();
        m_free.pop_back();

        return ptr;
    }


    inline void deallocate(const char *ptr)
    {
        if (ptr == nullptr) {
            return;
        }

        assert(isUsed(ptr));

        m_free.push_back(const_cast<char *>(ptr));
    }


private:
    // Only for the assert above: the buffer belongs to this pool and was not returned yet.
    inline bool isUsed(const char *ptr) const
    {
        for (const auto &block : m_data) {
            for (size_t i = 0; i < INIT_SIZE; ++i) {
                if (block.data() + i * CHUNK_SIZE == ptr) {
                    return std::find(m_free.begin(), m_free.end(), ptr) == m_free.end();
                }
            }
        }

        return false;
    }


    inline void resize()
    {
        m_data.emplace_back();
        m_free.reserve(m_data.size() * INIT_SIZE); // Room for every buffer, so deallocate() never allocates.

        for (size_t i = 0; i < INIT_SIZE; ++i) {
            m_free.push_back(m_data.back().data() + i * CHUNK_SIZE);
        }
    }


    std::list<std::array<char, CHUNK_SIZE * INIT_SIZE> > m_data;
    std::vector<char *> m_free; // Used as a stack, the last returned buffer is reused first.
};


} /* namespace xmrig */


#endif /* XMRIG_MEMPOOL_H */

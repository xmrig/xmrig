/* XMRig
 * Copyright (c) 2018-2020 SChernykh   <https://github.com/SChernykh>
 * Copyright (c) 2016-2020 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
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
#include <functional>
#include <map>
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

        const size_t i = m_free.front();
        std::pop_heap(m_free.begin(), m_free.end(), std::greater<size_t>());
        m_free.pop_back();

        return m_data.at(i / INIT_SIZE).data() + (i % INIT_SIZE) * CHUNK_SIZE;
    }


    inline void deallocate(const char *ptr)
    {
        if (ptr == nullptr) {
            return;
        }

        const auto it = m_indices.find(ptr);
        assert(it != m_indices.end());
        if (it != m_indices.end()) {
            assert(std::find(m_free.begin(), m_free.end(), it->second) == m_free.end());
            m_free.push_back(it->second);
            std::push_heap(m_free.begin(), m_free.end(), std::greater<size_t>());
        }
    }


private:
    inline void resize()
    {
        const size_t index = m_data.size();
        const size_t first = index * INIT_SIZE;
        m_free.reserve(first + INIT_SIZE);
        auto &data = m_data[index];

        // The free list is empty on growth. Ascending indices already form a min-heap.
        for (size_t i = 0; i < INIT_SIZE; ++i) {
            m_indices.emplace(data.data() + i * CHUNK_SIZE, first + i);
            m_free.push_back(first + i);
        }
    }


    std::map<const char *, size_t> m_indices;
    std::map<size_t, std::array<char, CHUNK_SIZE * INIT_SIZE> > m_data;
    std::vector<size_t> m_free;
};


} /* namespace xmrig */


#endif /* XMRIG_MEMPOOL_H */

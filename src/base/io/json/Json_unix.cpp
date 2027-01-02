/* XMRig
 * Copyright (c) 2018-2021 SChernykh   <https://github.com/SChernykh>
 * Copyright (c) 2016-2021 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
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

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>


#include "base/io/json/Json.h"
#include "3rdparty/rapidjson/document.h"
#include "3rdparty/rapidjson/istreamwrapper.h"


namespace xmrig {


static bool writeAll(int fd, const char *data, size_t size)
{
    while (size) {
        const auto written = write(fd, data, size);
        if (written < 0 && errno == EINTR) {
            continue;
        }

        if (written <= 0) {
            return false;
        }

        data += written;
        size -= static_cast<size_t>(written);
    }

    return true;
}


static bool saveInPlace(const std::string &path, const struct stat &st, const char *data, size_t size, int error)
{
    // Only fall back when replacement is blocked, never on a full disk or quota.
    if (error != EACCES && error != EPERM && error != EBUSY && error != EROFS && error != EXDEV && error != ENOTSUP) {
        return false;
    }

    const int fd = open(path.c_str(), O_WRONLY | O_NOFOLLOW);
    if (fd < 0) {
        return false;
    }

    struct stat target{};
    const bool saved = fstat(fd, &target) == 0 && target.st_dev == st.st_dev && target.st_ino == st.st_ino
                       && writeAll(fd, data, size) && ftruncate(fd, static_cast<off_t>(size)) == 0 && fsync(fd) == 0;

    return close(fd) == 0 && saved;
}


} // namespace xmrig


bool xmrig::Json::get(const char *fileName, rapidjson::Document &doc)
{
    std::ifstream ifs(fileName, std::ios_base::in | std::ios_base::binary);
    if (!ifs.is_open()) {
        return false;
    }

    rapidjson::IStreamWrapper isw(ifs);
    doc.ParseStream<rapidjson::kParseCommentsFlag | rapidjson::kParseTrailingCommasFlag>(isw);

    return !doc.HasParseError() && (doc.IsObject() || doc.IsArray());
}


bool xmrig::Json::saveFile(const char *fileName, const char *data, size_t size)
{
    struct stat st{};
    const bool exists = lstat(fileName, &st) == 0;
    if (!exists && errno != ENOENT) {
        return false;
    }

    std::string path(fileName);
    if (exists && S_ISLNK(st.st_mode)) {
        char *target = realpath(fileName, nullptr);
        if (!target) {
            return false;
        }

        path = target;
        free(target);
        if (stat(path.c_str(), &st) != 0) {
            return false;
        }
    }

    if (exists && (!S_ISREG(st.st_mode) || access(path.c_str(), W_OK) != 0)) {
        return false;
    }

    std::string tmp = path.substr(0, path.find_last_of('/') + 1) + ".xmrig-XXXXXX";
    const int fd = mkstemp(&tmp[0]);
    if (fd < 0) {
        return exists && saveInPlace(path, st, data, size, errno);
    }

    int error = 0;
    const bool written = writeAll(fd, data, size);
    if (written && exists && (fchown(fd, st.st_uid, st.st_gid) != 0 || fchmod(fd, st.st_mode & 0777) != 0)) {
        error = errno;
    }

    const bool saved = written && !error && fsync(fd) == 0;
    const bool closed = close(fd) == 0;
    if (saved && closed) {
        if (rename(tmp.c_str(), path.c_str()) == 0) {
            return true;
        }

        error = errno;
    }

    unlink(tmp.c_str());
    return exists && closed && error && saveInPlace(path, st, data, size, error);
}


bool xmrig::Json::convertOffset(const char* fileName, size_t offset, size_t& line, size_t& pos, std::vector<std::string>& s)
{
    std::ifstream ifs(fileName, std::ios_base::in | std::ios_base::binary);
    if (!ifs.is_open()) {
        return false;
    }

    return convertOffset(ifs, offset, line, pos, s);
}

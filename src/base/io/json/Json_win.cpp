/* XMRig
 * Copyright (c) 2018-2025 SChernykh   <https://github.com/SChernykh>
 * Copyright (c) 2016-2025 XMRig       <https://github.com/xmrig>, <support@xmrig.com>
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

#include <windows.h>


#if defined(__GNUC__) && !defined(__clang__)
#   include <fcntl.h>
#   include <sys/stat.h>
#   include <ext/stdio_filebuf.h>
#endif


#include <fstream>


#include "base/io/json/Json.h"
#include "base/io/log/Log.h"
#include "3rdparty/rapidjson/document.h"
#include "3rdparty/rapidjson/istreamwrapper.h"


namespace xmrig {


static std::wstring toUtf16(const char *str)
{
    const int size = static_cast<int>(strlen(str));
    std::wstring ret;

    int len = MultiByteToWideChar(CP_UTF8, 0, str, size, nullptr, 0);
    if (len > 0) {
        ret.resize(static_cast<size_t>(len));
        MultiByteToWideChar(CP_UTF8, 0, str, size, &ret[0], len);
    }

    return ret;
}


static std::string toUtf8(const std::wstring &str)
{
    const int size = static_cast<int>(str.size());
    const int len  = WideCharToMultiByte(CP_UTF8, 0, str.data(), size, nullptr, 0, nullptr, nullptr);
    std::string ret(len, '\0');
    if (len > 0) {
        WideCharToMultiByte(CP_UTF8, 0, str.data(), size, &ret[0], len, nullptr, nullptr);
    }

    return ret;
}


static bool writeAndClose(HANDLE file, const char *data, size_t size, bool truncate)
{
    DWORD written = 0;
    const bool saved = WriteFile(file, data, static_cast<DWORD>(size), &written, nullptr) && written == size
                       && (!truncate || SetEndOfFile(file)) && FlushFileBuffers(file);

    return CloseHandle(file) && saved;
}


static bool saveInPlace(const std::wstring &path, const char *data, size_t size, DWORD error)
{
    if (error != ERROR_ACCESS_DENIED && error != ERROR_SHARING_VIOLATION) {
        return false;
    }

    HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    return file != INVALID_HANDLE_VALUE && writeAndClose(file, data, size, true);
}


#if defined(_MSC_VER) || defined(_LIBCPP_HAS_OPEN_WITH_WCHAR)
#   define OPEN_IFS(name)                                                               \
    std::ifstream ifs(toUtf16(name).c_str(), std::ios_base::in | std::ios_base::binary);\
    if (!ifs.is_open()) {                                                               \
        return false;                                                                   \
    }
#elif defined(__GNUC__)
#   define OPEN_IFS(name)                                                               \
    const int fd = _wopen(toUtf16(name).c_str(), _O_RDONLY | _O_BINARY);                \
    if (fd == -1) {                                                                     \
        return false;                                                                   \
    }                                                                                   \
    __gnu_cxx::stdio_filebuf<char> buf(fd, std::ios_base::in | std::ios_base::binary);  \
    std::istream ifs(&buf);
#else
#   define OPEN_IFS(name)                                                               \
    std::ifstream ifs(name, std::ios_base::in | std::ios_base::binary);                 \
    if (!ifs.is_open()) {                                                               \
        return false;                                                                   \
    }
#endif

} // namespace xmrig


bool xmrig::Json::get(const char *fileName, rapidjson::Document &doc)
{
    OPEN_IFS(fileName)

    using namespace rapidjson;
    IStreamWrapper isw(ifs);
    doc.ParseStream<kParseCommentsFlag | kParseTrailingCommasFlag>(isw);

    return !doc.HasParseError() && (doc.IsObject() || doc.IsArray());
}


bool xmrig::Json::saveFile(const char *fileName, const char *data, size_t size)
{
    auto path = toUtf16(fileName);
    if (path.empty() || size > MAXDWORD) {
        return false;
    }

    DWORD attributes = GetFileAttributesW(path.c_str());
    if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
        HANDLE target = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (target == INVALID_HANDLE_VALUE) {
            return false;
        }

        const DWORD capacity = GetFinalPathNameByHandleW(target, nullptr, 0, 0);
        path.resize(capacity);
        const DWORD length = capacity ? GetFinalPathNameByHandleW(target, &path[0], capacity, 0) : 0;
        CloseHandle(target);
        if (!length || length >= capacity) {
            return false;
        }

        path.resize(length);
        attributes = GetFileAttributesW(path.c_str());
    }

    const bool exists = attributes != INVALID_FILE_ATTRIBUTES;
    if (exists && (attributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_READONLY | FILE_ATTRIBUTE_REPARSE_POINT))) {
        return false;
    }

    const auto prefix = path.substr(0, path.find_last_of(L"/\\:") + 1) + L".xmrig-" + std::to_wstring(GetCurrentProcessId()) + L"-";
    std::wstring tmp;
    std::wstring backup;
    HANDLE file = INVALID_HANDLE_VALUE;

    for (DWORD i = 0; i < 10; ++i) {
        tmp = prefix + std::to_wstring(GetTickCount() + i);
        backup = tmp + L".bak";
        if (GetFileAttributesW(backup.c_str()) != INVALID_FILE_ATTRIBUTES) {
            continue;
        }

        file = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file != INVALID_HANDLE_VALUE) {
            break;
        }

        const DWORD error = GetLastError();
        if (error != ERROR_FILE_EXISTS) {
            return exists && saveInPlace(path, data, size, error);
        }
    }

    if (file == INVALID_HANDLE_VALUE) {
        return false;
    }

    DWORD error = ERROR_SUCCESS;
    if (writeAndClose(file, data, size, false)) {
        if (!exists) {
            if (MoveFileW(tmp.c_str(), path.c_str())) {
                return true;
            }
        }
        else if (ReplaceFileW(path.c_str(), tmp.c_str(), backup.c_str(), 0, nullptr, nullptr)) {
            if (!DeleteFileW(backup.c_str())) {
                LOG_WARN("Unable to remove configuration backup \"%s\".", toUtf8(backup).c_str());
            }

            return true;
        }
        else {
            error = GetLastError();
        }

        if (error == ERROR_UNABLE_TO_MOVE_REPLACEMENT_2) {
            // ReplaceFile moved the original to the backup before the final rename failed.
            if (!MoveFileW(backup.c_str(), path.c_str())) {
                LOG_ERR("Unable to restore configuration from \"%s\".", toUtf8(backup).c_str());
            }
        }
    }

    DeleteFileW(tmp.c_str());
    return error != ERROR_SUCCESS && saveInPlace(path, data, size, error);
}


bool xmrig::Json::convertOffset(const char *fileName, size_t offset, size_t &line, size_t &pos, std::vector<std::string> &s)
{
    OPEN_IFS(fileName)

    return convertOffset(ifs, offset, line, pos, s);
}

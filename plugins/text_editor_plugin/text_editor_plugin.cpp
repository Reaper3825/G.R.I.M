#include "core/plugin_api.hpp"
#include "core/plugin_tool_result.hpp"

#ifdef _WIN32
#include <Windows.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr size_t maxFileBytes = 64 * 1024;
constexpr size_t pageBytes = 2048;
constexpr size_t maxMatches = 25;
constexpr std::string_view utf8Bom = "\xef\xbb\xbf";
std::mutex editorMutex;

struct Failure : std::runtime_error {
    const char* code;
    Failure(const char* code, const char* message) : std::runtime_error(message), code(code) {}
};

struct CloseFile {
    void operator()(HANDLE handle) const noexcept { CloseHandle(handle); }
};
using File = std::unique_ptr<void, CloseFile>;

bool driveLetter(wchar_t ch) {
    return (ch >= L'A' && ch <= L'Z') || (ch >= L'a' && ch <= L'z');
}

// Pin the root and every parent without share-delete. Open each component
// itself so a junction, symlink or other reparse point cannot redirect the path.
void pinDirectory(const std::wstring& path, std::vector<File>& pins) {
    const auto handle = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ,
        nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        throw Failure("ERR_EDITOR_PATH", "The folder is missing or inaccessible.");
    File directory(handle);
    FILE_ATTRIBUTE_TAG_INFO info{};
    if (!GetFileInformationByHandleEx(handle, FileAttributeTagInfo, &info, sizeof(info)) ||
        !(info.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) || (info.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
        throw Failure("ERR_EDITOR_PATH", "Use an ordinary folder.");
    pins.push_back(std::move(directory));
}

std::wstring filePath(const char* root, std::string_view document, std::vector<File>& pins) {
    auto input = fs::u8path(document).native();
    if (!root) std::replace(input.begin(), input.end(), L'\\', L'/');
    const bool drivePath = input.size() >= 3 && driveLetter(input[0]) && input[1] == L'/';
    const bool absolute = input.size() >= 4 && driveLetter(input[0]) && input[1] == L':' && input[2] == L'/';
    if (input.size() > 1024 || (!drivePath && (root || !absolute)))
        throw Failure("ERR_EDITOR_PATH", root ? "Use a drive-relative Sandbox path such as D/notes.txt." :
            "Use a local drive path such as D/notes.txt or D:/notes.txt.");

    std::wstring path = L"\\\\?\\";
    std::wstring_view remaining(input);
    if (root) {
        const auto base = fs::u8path(root);
        const auto drive = base.root_name().native();
        if (!base.is_absolute() || drive.size() != 2 || !driveLetter(drive[0]) || drive[1] != L':')
            throw Failure("ERR_EDITOR_PATH", "Sandbox requires a local profile drive directory.");
        path += base.lexically_normal().make_preferred().native();
        while (path.size() > 7 && path.back() == L'\\') path.pop_back();
    } else {
        path += input.front();
        path += L":\\";
        remaining.remove_prefix(absolute ? 3 : 2);
    }
    if (remaining.find_first_of(L"\\:<>\"|?*") != std::wstring::npos ||
        std::any_of(remaining.begin(), remaining.end(), [](wchar_t ch) { return ch < L' '; }))
        throw Failure("ERR_EDITOR_PATH", "Use ordinary file and folder names.");

    pinDirectory(path, pins);
    for (;;) {
        const auto slash = remaining.find(L'/');
        const auto part = remaining.substr(0, slash);
        if (part.empty() || part.size() > 255 || part.back() == L'.' || part.back() == L' ')
            throw Failure("ERR_EDITOR_PATH", "Use ordinary path components without trailing dots or spaces.");
        if (path.back() != L'\\') path += L'\\';
        path += part;
        if (slash == std::wstring_view::npos) return path;
        pinDirectory(path, pins);
        remaining.remove_prefix(slash + 1);
    }
}

File openTextFile(const std::wstring& path) {
    const auto handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        const auto error = GetLastError();
        if (error == ERROR_FILE_NOT_FOUND)
            throw Failure("ERR_EDITOR_NOT_FOUND", "The file does not exist.");
        throw Failure("ERR_EDITOR_IO", "Cannot open the text file.");
    }
    File file(handle);
    BY_HANDLE_FILE_INFORMATION info{};
    if (GetFileType(handle) != FILE_TYPE_DISK || !GetFileInformationByHandle(handle, &info) ||
        (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) || info.nNumberOfLinks != 1)
        throw Failure("ERR_EDITOR_PATH", "Use an ordinary, unlinked text file.");
    return file;
}

void validateText(std::string_view bytes) {
    if (bytes.size() > maxFileBytes)
        throw Failure("ERR_EDITOR_SIZE", "Text files are limited to 64 KiB.");
    if ((!bytes.empty() && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes.data(),
            static_cast<int>(bytes.size()), nullptr, 0)) ||
        std::any_of(bytes.begin(), bytes.end(), [](unsigned char ch) {
            return ch < ' ' && ch != '\n' && ch != '\r' && ch != '\t';
        }))
        throw Failure("ERR_EDITOR_TEXT", "The file or edit must contain plain UTF-8 text.");
}

std::string readBytes(HANDLE file) {
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(file, &size)) throw Failure("ERR_EDITOR_IO", "Cannot read the file size.");
    if (size.QuadPart > maxFileBytes) throw Failure("ERR_EDITOR_SIZE", "Text files are limited to 64 KiB.");
    std::string bytes(static_cast<size_t>(size.QuadPart), '\0');
    DWORD count = 0;
    if (!bytes.empty() && (!ReadFile(file, bytes.data(), static_cast<DWORD>(bytes.size()), &count, nullptr) || count != bytes.size()))
        throw Failure("ERR_EDITOR_IO", "Cannot read the complete file.");
    validateText(bytes);
    return bytes;
}

std::string revision(std::string_view bytes) {
    // FNV-1a identifies the text snapshot for stale-edit detection.
    uint64_t hash = 14695981039346656037ull;
    for (const unsigned char byte : bytes) hash = (hash ^ byte) * 1099511628211ull;
    return std::to_string(hash);
}

void save(const std::wstring& path, std::string_view bytes, bool replace) {
    static std::atomic_uint64_t sequence{0};
    const auto temporary = path.substr(0, path.find_last_of(L'\\') + 1) + L".grim-editor-" +
        std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(GetTickCount64()) + L"-" +
        std::to_wstring(++sequence) + L".tmp";
    File staged;
    const auto handle = CreateFileW(temporary.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        throw Failure("ERR_EDITOR_IO", "Cannot stage the edit.");
    staged.reset(handle);
    try {
        DWORD count = 0;
        if ((!bytes.empty() && (!WriteFile(handle, bytes.data(), static_cast<DWORD>(bytes.size()), &count, nullptr) ||
             count != bytes.size())) || !FlushFileBuffers(handle))
            throw Failure("ERR_EDITOR_IO", "Cannot write the complete edit.");

        const auto nameBytes = path.size() * sizeof(wchar_t);
        const auto size = sizeof(FILE_RENAME_INFO) + nameBytes;
        std::vector<std::byte> storage(size);
        auto* rename = new (storage.data()) FILE_RENAME_INFO{};
        // POSIX replacement keeps the old file handle open so other callers
        // cannot write the bytes between the revision check and the commit.
        if (replace) rename->Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
        rename->FileNameLength = static_cast<DWORD>(nameBytes);
        std::memcpy(rename->FileName, path.data(), nameBytes);
        if (!SetFileInformationByHandle(handle, FileRenameInfoEx, rename, static_cast<DWORD>(size))) {
            const auto error = GetLastError();
            if (!replace && (error == ERROR_ALREADY_EXISTS || error == ERROR_FILE_EXISTS))
                throw Failure("ERR_EDITOR_EXISTS", "A file already exists at this path.");
            throw Failure("ERR_EDITOR_IO", "Cannot commit the edit.");
        }
    } catch (...) {
        FILE_DISPOSITION_INFO cleanup{TRUE};
        SetFileInformationByHandle(handle, FileDispositionInfo, &cleanup, sizeof(cleanup));
        throw;
    }
}

bool isUtf8Boundary(std::string_view text, size_t offset) {
    return offset == text.size() || (static_cast<unsigned char>(text[offset]) & 0xc0) != 0x80;
}

size_t boundedInteger(const Json& value, size_t minimum, size_t maximum, const char* message) {
    if (!value.is_number_integer() || value.get<uint64_t>() < minimum || value.get<uint64_t>() > maximum)
        throw Failure("ERR_EDITOR_POSITION", message);
    return value.get<size_t>();
}

class Lines {
public:
    struct Line { size_t start, end; };

    explicit Lines(std::string_view text) : text_(text) {
        size_t start = 0;
        for (;;) {
            const auto end = text.find_first_of("\r\n", start);
            if (end == std::string_view::npos) break;
            lines_.push_back({start, end});
            start = end + 1;
            if (text[end] == '\r' && start < text.size() && text[start] == '\n') ++start;
        }
        lines_.push_back({start, text.size()});
    }

    size_t size() const { return lines_.size(); }
    size_t lineNumber(const Json& value) const {
        return boundedInteger(value, 1, size(), "The line number is outside the document.");
    }
    size_t lineStart(size_t line) const { return lines_[line - 1].start; }
    size_t afterLine(size_t line) const { return line < size() ? lines_[line].start : text_.size(); }

    size_t offset(const Json& point) const {
        const auto& line = lines_[lineNumber(point.at("line")) - 1];
        const auto column = boundedInteger(point.at("column"), 1, line.end - line.start + 1,
                                           "The column is outside the line.");
        auto byte = line.start;
        for (size_t character = 1; character < column; ++character) {
            if (byte == line.end) throw Failure("ERR_EDITOR_POSITION", "The column is outside the line.");
            do { ++byte; } while (!isUtf8Boundary(text_, byte));
        }
        return byte;
    }

    bool isPosition(size_t offset) const {
        // Treat CRLF as one line break. A position can be on either side of it.
        return offset == 0 || offset == text_.size() || text_[offset - 1] != '\r' || text_[offset] != '\n';
    }

    Json position(size_t offset) const {
        const auto line = std::upper_bound(lines_.begin(), lines_.end(), offset,
            [](size_t byte, const Line& candidate) { return byte < candidate.start; }) - 1;
        size_t column = 1;
        for (auto byte = line->start; byte < offset; ++byte)
            if (isUtf8Boundary(text_, byte)) ++column;
        return {{"line", line - lines_.begin() + 1}, {"column", column}};
    }

private:
    std::string_view text_;
    std::vector<Line> lines_;
};

size_t readOffset(const Json& arguments, const Lines& lines, std::string_view text, size_t start, size_t end) {
    const auto offset = boundedInteger(arguments.value("offset", Json(start)), start, end,
                                       "Use a byte offset within the selected text.");
    if (!isUtf8Boundary(text, offset) || !lines.isPosition(offset))
        throw Failure("ERR_EDITOR_OFFSET", "The offset must start at a UTF-8 character or line break boundary.");
    return offset;
}

Json readText(const Json& arguments, const Lines& lines, std::string_view text) {
    const auto firstLine = lines.lineNumber(arguments.value("start_line", Json(1)));
    const auto lastLine = lines.lineNumber(arguments.value("end_line", Json(lines.size())));
    if (lastLine < firstLine) throw Failure("ERR_EDITOR_RANGE", "The end line precedes the start line.");
    const auto limit = lines.afterLine(lastLine);
    const auto offset = readOffset(arguments, lines, text, lines.lineStart(firstLine), limit);
    auto end = std::min(offset + pageBytes, limit);
    while (!isUtf8Boundary(text, end) || !lines.isPosition(end)) --end;
    return {{"text", text.substr(offset, end - offset)}, {"total_lines", lines.size()},
            {"offset", offset}, {"next_offset", end == limit ? Json(nullptr) : Json(end)}};
}

Json searchText(const Json& arguments, const Lines& lines, std::string_view text) {
    const auto& query = arguments.at("query").get_ref<const std::string&>();
    if (query.empty()) throw Failure("ERR_EDITOR_ARGUMENTS", "The search query must be nonempty.");
    validateText(query);
    auto offset = readOffset(arguments, lines, text, 0, text.size());
    auto matches = Json::array();
    Json nextOffset = nullptr;
    while ((offset = text.find(query, offset)) != std::string_view::npos) {
        const auto end = offset + query.size();
        if (!lines.isPosition(offset) || !lines.isPosition(end)) {
            ++offset;
            continue;
        }
        if (matches.size() == maxMatches) {
            nextOffset = offset;
            break;
        }
        matches.push_back({{"start", lines.position(offset)}, {"end", lines.position(end)}});
        offset = end;
    }
    return {{"matches", std::move(matches)}, {"next_offset", std::move(nextOffset)}};
}

std::pair<size_t, size_t> exactMatch(const Json& arguments, std::string_view text) {
    const auto& oldText = arguments.at("old").get_ref<const std::string&>();
    if (oldText.empty()) throw Failure("ERR_EDITOR_ARGUMENTS", "The text to match must be nonempty.");
    validateText(oldText);
    const auto start = text.find(oldText);
    if (start == std::string_view::npos)
        throw Failure("ERR_EDITOR_NO_MATCH", "The file does not contain that exact text.");
    if (text.find(oldText, start + 1) != std::string_view::npos)
        throw Failure("ERR_EDITOR_AMBIGUOUS", "The text occurs more than once. Include surrounding text.");
    return {start, start + oldText.size()};
}

std::pair<size_t, size_t> editRange(std::string_view id, const Json& arguments, const Lines& lines) {
    if (id == "insert") {
        const auto offset = lines.offset(arguments.at("position"));
        return {offset, offset};
    }
    const auto& range = arguments.at("range");
    const auto start = lines.offset(range.at("start"));
    const auto end = lines.offset(range.at("end"));
    if (end < start) throw Failure("ERR_EDITOR_RANGE", "The range end precedes its start.");
    return {start, end};
}

GrimToolReply savedFileReply(const char* message, Json payload, bool sandbox) {
    const auto feedback = std::string(message) + '\n' + payload.dump();
    auto result = GRIM::MMO::makeToolResult(true, feedback, "ERR_NONE", "text editing", std::move(payload));
    if (sandbox) {
        const auto& saved = result.at("payload");
        result["effects"] = Json::array({{{"type", "file_written"}, {"path", saved.at("document")},
                                          {"revision", saved.at("revision")}}});
    }
    return grim::toolReply(result);
}

GrimToolReply execute(std::string_view id, const GrimToolCall& call, const char* root) {
    const auto arguments = Json::parse(call.arguments, call.arguments + call.arguments_size);
    if (!arguments.is_object()) throw Failure("ERR_EDITOR_ARGUMENTS", "Enter a JSON argument object.");
    const auto& name = arguments.at("document").get_ref<const std::string&>();
    std::lock_guard lock(editorMutex);
    std::vector<File> directories;
    const auto path = filePath(root, name, directories);

    if (id == "create") {
        const auto& bytes = arguments.at("text").get_ref<const std::string&>();
        validateText(bytes);
        Json result{{"document", name}, {"bytes", bytes.size()}, {"revision", revision(bytes)}};
        save(path, bytes, false);
        return savedFileReply("Created and saved the file.", std::move(result), root != nullptr);
    }

    const auto file = openTextFile(path);
    auto bytes = readBytes(file.get());
    const auto currentRevision = revision(bytes);
    const size_t bomSize = std::string_view(bytes).substr(0, utf8Bom.size()) == utf8Bom ? utf8Bom.size() : 0;
    const std::string_view text(bytes.data() + bomSize, bytes.size() - bomSize);
    const Lines lines(text);
    if (id == "read" || id == "search") {
        auto result = id == "read" ? readText(arguments, lines, text) : searchText(arguments, lines, text);
        result["document"] = name;
        result["revision"] = currentRevision;
        const auto feedback = result.dump();
        return grim::toolReply(true, feedback, "ERR_NONE", "text editing", std::move(result));
    }

    const bool literal = id == "replace" && arguments.contains("old");
    if (id == "replace" && ((literal && (arguments.contains("range") || arguments.contains("text"))) ||
                            (!literal && arguments.contains("new"))))
        throw Failure("ERR_EDITOR_ARGUMENTS", "Choose either exact-match or range replacement.");
    const auto suppliedRevision = arguments.find("revision");
    if (literal && suppliedRevision == arguments.end())
        throw Failure("ERR_EDITOR_ARGUMENTS", "Exact-match replacement requires a revision from read or search.");
    if (suppliedRevision != arguments.end() && suppliedRevision->get_ref<const std::string&>() != currentRevision)
        throw Failure("ERR_EDITOR_STALE", "The file changed. Read again to get its current revision.");

    const auto [start, end] = literal ? exactMatch(arguments, text) : editRange(id, arguments, lines);
    std::string_view replacement;
    if (id != "delete") replacement = arguments.at(literal ? "new" : "text").get_ref<const std::string&>();
    validateText(replacement);
    if (replacement == text.substr(start, end - start)) {
        Json result{{"document", name}, {"bytes", bytes.size()}, {"revision", currentRevision}};
        const auto feedback = "The document already has the requested text.\n" + result.dump();
        return grim::toolReply(true, feedback, "ERR_NONE", "text editing", std::move(result));
    }
    bytes.replace(bomSize + start, end - start, replacement);
    validateText(bytes);
    Json result{{"document", name}, {"bytes", bytes.size()}, {"revision", revision(bytes)}};
    save(path, bytes, true);
    return savedFileReply("Saved the edit.", std::move(result), root != nullptr);
}

GrimToolReply dispatch(const char* tool, const GrimToolCall* call, const char* root) {
    if (!tool || !call || call->struct_size != sizeof(GrimToolCall) || !call->arguments)
        return {GRIM_ERROR_INVALID_PARAM};
    const std::string_view id(tool);
    if (id != "read" && id != "create" && id != "replace" && id != "insert" && id != "delete" && id != "search")
        return {GRIM_ERROR_NOT_FOUND};
    try {
        if (!call->arguments_size || call->arguments_size > 512)
            throw Failure("ERR_EDITOR_ARGUMENTS", "Enter one JSON argument object of up to 512 bytes.");
        return execute(id, *call, root);
    } catch (const Failure& error) {
        return grim::toolReply(false, error.what(), error.code, "text editing");
    } catch (const Json::exception&) {
        return grim::toolReply(false, "Check the JSON argument fields for this action.", "ERR_EDITOR_ARGUMENTS", "text editing");
    } catch (...) {
        return {GRIM_ERROR_UNKNOWN};
    }
}
}

extern "C" PLUGIN_EXPORT GrimToolReply grim_plugin_dispatch_sandbox_tool(
    const char* tool, const GrimToolCall* call, const char* root) {
    if (!root || !*root) return {GRIM_ERROR_INVALID_PARAM};
    return dispatch(tool, call, root);
}
#endif

extern "C" PLUGIN_EXPORT GrimResult grim_plugin_init(const GrimPluginAPI* table, GrimPluginHandle instance) {
    const grim::PluginHost api{table, instance};
    if (!api || (api->api_version >> 16) != GRIM_API_VERSION_MAJOR || api->api_version < GRIM_API_VERSION)
        return GRIM_ERROR_API_VERSION_MISMATCH;
    return GRIM_OK;
}

extern "C" PLUGIN_EXPORT GrimToolReply grim_plugin_dispatch_tool(const char* tool, const GrimToolCall* call) {
#ifdef _WIN32
    return dispatch(tool, call, nullptr);
#else
    return {GRIM_ERROR_UNSUPPORTED};
#endif
}

extern "C" PLUGIN_EXPORT void grim_plugin_shutdown() {}

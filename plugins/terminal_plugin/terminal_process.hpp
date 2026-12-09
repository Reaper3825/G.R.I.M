#pragma once
#include <chrono>
#include <string>
#include <string_view>
#include <vector>

namespace GRIM::Terminal {
struct ProcessResult {
    std::string out, err;
    int exitCode = -1;
    bool timedOut = false, truncated = false;
};

ProcessResult run(const std::vector<std::wstring>& arguments, std::chrono::milliseconds timeout,
                  const wchar_t* directory = nullptr);
std::wstring utf16(std::string_view text);
std::wstring dockerExecutable();
std::wstring localShellExecutable();
}

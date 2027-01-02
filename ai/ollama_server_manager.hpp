#pragma once

namespace GRIM {

inline constexpr char localOllamaUrl[] = "http://127.0.0.1:11434";

// Bootstrap and teardown own the server, independently of model requests.
bool startOllamaServer();
void stopOllamaServer();

} // namespace GRIM

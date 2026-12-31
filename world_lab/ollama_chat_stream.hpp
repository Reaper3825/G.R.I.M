#pragma once

#include <atomic>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <nlohmann/json.hpp>

namespace GRIM::WorldLab {

// Owns the streaming response shared by the HTTP worker and the Live view.
class OllamaChatStream {
public:
    struct Result { std::string body, raw, error; };

    bool append(std::string_view bytes) {
        const std::lock_guard lock(mutex_);
        raw_.append(bytes);
        pending_.append(bytes);
        std::size_t start = 0;
        for (auto newline = pending_.find('\n', start); newline != std::string::npos;
             newline = pending_.find('\n', start)) {
            if (!consume(std::string_view(pending_).substr(start, newline - start))) return false;
            start = newline + 1;
        }
        pending_.erase(0, start);
        return !cancelled();
    }

    std::string snapshot() const {
        const std::lock_guard lock(mutex_);
        return body();
    }

    Result finish(long status, std::string transportError) {
        const std::lock_guard lock(mutex_);
        if (error_.empty() && transportError.empty() && !pending_.empty()) consume(pending_);
        auto error = error_.empty() ? std::move(transportError) : error_;
        if (error.empty() && status == 200 &&
            (!last_.is_object() || !last_.contains("done") || last_.at("done") != true)) {
            error = "Ollama stream ended before completing the turn.";
            if (last_.is_object() && last_.contains("error") && last_.at("error").is_string())
                error = last_.at("error").get<std::string>();
        }
        return {body(), std::move(raw_), std::move(error)};
    }

    void cancel() { cancelled_ = true; }
    bool cancelled() const { return cancelled_; }

private:
    bool consume(std::string_view line) {
        if (line.find_first_not_of(" \t\r\n") == std::string_view::npos) return true;
        auto frame = nlohmann::json::parse(line, nullptr, false);
        if (!frame.is_object()) {
            error_ = "Invalid JSON in Ollama response stream.";
            return false;
        }
        if (const auto delta = frame.find("message"); delta != frame.end() && delta->is_object()) {
            for (const auto* key : {"thinking", "content"}) {
                const auto part = delta->find(key);
                if (part != delta->end() && part->is_string()) {
                    if (!message_.contains(key)) message_[key] = "";
                    message_[key].get_ref<std::string&>() += part->get_ref<const std::string&>();
                }
            }
        }
        last_ = std::move(frame);
        return true;
    }

    std::string body() const {
        if (!last_.is_object()) return {};
        auto response = last_;
        response["message"] = message_;
        return response.dump();
    }

    mutable std::mutex mutex_;
    std::atomic_bool cancelled_{false};
    std::string raw_, pending_, error_;
    nlohmann::json message_ = {{"role", "assistant"}, {"content", ""}};
    nlohmann::json last_;
};

}

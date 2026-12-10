#pragma once
#include "textworld_action_catalog.generated.hpp"
#include <algorithm>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace GRIM::WorldLab {
class TextWorldCommands {
public:
    struct Match {
        std::string_view id;
        std::vector<std::string> arguments;
    };

    std::vector<Match> match(std::string_view command) const {
        std::vector<Match> matches;
        for (const auto& rule : rules_) {
            std::match_results<std::string_view::const_iterator> fields;
            if (!std::regex_match(command.begin(), command.end(), fields, rule.pattern)) continue;
            Match match{rule.id, {}};
            for (size_t i = 1; i < fields.size(); ++i) match.arguments.push_back(fields[i].str());
            matches.push_back(std::move(match));
        }
        return matches;
    }

    const std::string& pattern(std::string_view id) const {
        const auto rule = std::find_if(rules_.begin(), rules_.end(), [&](const auto& entry) { return entry.id == id; });
        if (rule == rules_.end()) throw std::logic_error("Unknown TextWorld command: " + std::string(id));
        return rule->text;
    }

    std::string format(std::string_view id, std::initializer_list<std::string_view> args = {}) const {
        const auto& text = pattern(id);
        std::string result;
        size_t start = 0;
        for (const auto argument : args) {
            const auto slot = text.find('{', start);
            if (slot == std::string::npos) throw std::logic_error("Too many TextWorld command arguments");
            result.append(text, start, slot - start);
            result += argument;
            start = text.find('}', slot) + 1;
        }
        if (text.find('{', start) != std::string::npos) throw std::logic_error("Missing TextWorld command argument");
        result.append(text, start);
        return result;
    }

    static const TextWorldCommands& live() {
        static const TextWorldCommands commands;
        return commands;
    }

private:
    struct Rule {
        std::string id, text;
        std::regex pattern;
    };

    static std::regex compilePattern(std::string_view text) {
        std::string expression;
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] == '{') {
                i = text.find('}', i + 1);
                if (i == std::string_view::npos) throw std::logic_error("Invalid TextWorld command template");
                expression += "(.+)";
                continue;
            }
            if (std::string_view(R"(\.^$|()[]*+?)").find(text[i]) != std::string_view::npos) expression += '\\';
            expression += text[i];
        }
        return std::regex(expression, std::regex::icase | std::regex::optimize);
    }

    TextWorldCommands() {
        const auto catalog = nlohmann::json::parse(kTextWorldActionCatalog);
        for (const auto& entry : catalog.at("live_commands")) {
            auto text = entry.at("command").get<std::string>();
            auto pattern = compilePattern(text);
            rules_.push_back({entry.at("id").get<std::string>(), std::move(text), std::move(pattern)});
        }
    }

    std::vector<Rule> rules_;
};
}


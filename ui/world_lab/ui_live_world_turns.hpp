#pragma once
#include "world_lab/live_world_model.hpp"
#include "world_lab/live_world_turn_details.hpp"
#include "ui/primitives/ui_dropdown.hpp"
#include "ui/primitives/ui_textarea.hpp"
#include <array>

class UILiveWorldTurns {
public:
    UILiveWorldTurns(const GRIM::WorldLab::LiveWorldModelRun& model,
                     const GRIM::WorldLab::LiveWorldSession& session, const std::filesystem::path& directory)
        : model_(model), session_(session), directory_(directory),
          source_("", {"Current run"}, 0, [this](int index, const auto&) { selectSource(index); }),
          turn_("", {"Latest turn"}, 0, [this](int, const auto&) { refresh(true); }),
          detail_("", {"Model input", "Reply and outcome", "Raw JSON"}, 0, [this](int, const auto&) { refresh(true); }) {
        text_.setReadOnly(true);
        for (auto* dropdown : dropdowns()) dropdown->setFullWidth(true);
    }

    std::array<UIDropdown*, 3> dropdowns() { return {&source_, &turn_, &detail_}; }
    UITextArea& textArea() { return text_; }

    void reloadCaptures() {
        const auto selected = source_.getSelectedItem();
        std::error_code error;
        std::vector<std::string> files;
        for (std::filesystem::directory_iterator it(directory_, error), end; !error && it != end; it.increment(error)) {
            const auto filename = it->path().filename().string();
            if (filename.starts_with("ollama-capture-") && it->path().extension() == ".json" && it->is_regular_file(error))
                files.push_back(filename);
        }
        std::sort(files.rbegin(), files.rend());
        files.insert(files.begin(), "Current run");
        source_.cancelInput();
        source_.collapse();
        source_.setItems(files);
        const auto index = std::find(files.begin(), files.end(), selected);
        const auto restored = index == files.end() ? 0 : static_cast<int>(index - files.begin());
        source_.setSelectedIndex(restored);
        if (index == files.end()) selectSource(0);
        else refresh(true);
    }

    void refresh(bool force = false) {
        if (!force && (source_.getSelectedIndex() > 0 || model_.traceRevision() == revision_)) return;
        revision_ = model_.traceRevision();
        const bool live = source_.getSelectedIndex() == 0;
        const auto count = live ? model_.turns().size() : saved_.turns.size();
        if (count != turnCount_) {
            if (live && turnCount_ == 0 && count > 0 && detail_.getSelectedIndex() == 0)
                detail_.setSelectedIndex(1);
            if (count < turnCount_) turn_.setSelectedIndex(0);
            turnCount_ = count;
            std::vector<std::string> turns{"Latest turn"};
            for (std::size_t i = 0; i < count; ++i) turns.push_back("Turn " + std::to_string(i + 1));
            turn_.cancelInput();
            turn_.collapse();
            turn_.setItems(turns);
        }
        if (!loadError_.empty()) return show(loadError_);
        if (!count) return show(live ? "Run Qwen to inspect its first request here." : "This capture contains no model turns.");
        const auto selected = turn_.getSelectedIndex();
        const auto index = selected > 0 ? static_cast<std::size_t>(selected - 1) : count - 1;
        try {
            const auto record = live ? model_.turns().at(index).toJson(index + 1) : saved_.turns.at(index);
            const auto& history = live ? session_.history() : saved_.history;
            const auto mode = static_cast<GRIM::WorldLab::TurnDetails>(detail_.getSelectedIndex());
            show("Turn " + std::to_string(index + 1) + "\n\n" +
                 GRIM::WorldLab::formatModelTurn(record, history, mode, live ? std::string{} : saved_.historyError),
                 live && selected == 0 && record.contains("awaiting_reply") && mode == GRIM::WorldLab::TurnDetails::Outcome);
        } catch (const std::exception& error) {
            show("Cannot display this turn. " + std::string(error.what()));
        }
    }

    void layout(Vec2 origin, Vec2 size) {
        const auto half = std::max(1.f, (size.x - 6) / 2);
        source_.setPosition(origin);
        source_.setSize({size.x, 26});
        turn_.setPosition({origin.x, origin.y + 30});
        turn_.setSize({half, 26});
        detail_.setPosition({origin.x + half + 6, origin.y + 30});
        detail_.setSize({half, 26});
        text_.setPosition({origin.x, origin.y + 60});
        text_.setSize({size.x, std::max(1.f, size.y - 60)});
    }

private:
    void selectSource(int index) {
        saved_ = {};
        loadError_.clear();
        if (index > 0) {
            try { saved_ = GRIM::WorldLab::loadSavedModelTurns(directory_ / source_.getSelectedItem()); }
            catch (const std::exception& error) { loadError_ = "Cannot open model capture. " + std::string(error.what()); }
        }
        turn_.setSelectedIndex(0);
        refresh(true);
    }

    void show(const std::string& text, bool followTail = false) {
        if (displayed_ == text) return;
        displayed_ = text;
        text_.setText(text);
        if (followTail) text_.scrollToBottom();
        else text_.scrollToTop();
    }

    const GRIM::WorldLab::LiveWorldModelRun& model_;
    const GRIM::WorldLab::LiveWorldSession& session_;
    const std::filesystem::path& directory_;
    UIDropdown source_, turn_, detail_;
    UITextArea text_{"", "", {}};
    GRIM::WorldLab::SavedModelTurns saved_;
    std::size_t revision_ = 0, turnCount_ = 0;
    std::string loadError_, displayed_;
};

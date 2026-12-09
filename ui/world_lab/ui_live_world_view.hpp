#pragma once
#include "live_world_model.hpp"
#include "live_world_profile_assignments.hpp"
#include "live_world_session.hpp"
#include "ui_live_world_turns.hpp"
#include "world_goal.hpp"
#include "ui_world_canvas.hpp"
#include "ui/primitives/ui_button.hpp"
#include "ui/primitives/ui_dropdown.hpp"
#include "ui/primitives/ui_inputbox.hpp"
#include "ui/primitives/ui_textarea.hpp"
#include "ui/overlay_renderer.hpp"
#include "ui/primitives/ui_panel.hpp"
#include "core/input_parser.hpp"
#include <memory>
#include "ui/primitives/ui_grid.hpp"
#include "ui/primitives/ui_scrollbox.hpp"
#include "ui/primitives/ui_split_pane.hpp"
#include <chrono>
#include <format>

// Separate live view keeps the authored document independent of live topology.
class UILiveWorldView {
public:
    UILiveWorldView(std::vector<GRIM::MMO::ProviderSnapshot> providers,
                    const std::filesystem::path& navigationPath,
                    std::filesystem::path capturesDirectory, std::filesystem::path profileManifest = {})
        : session_(std::move(providers), navigationPath), capturesDirectory_(std::move(capturesDirectory)),
          profileManifest_(std::move(profileManifest)), turnInspector_(model_, session_, capturesDirectory_) {
        editor_.reset(session_.document());
        canvas_.selectionOnly = true;
        canvas_.radialPaths = true;
        canvas_.showRoomLabels = false;
        canvas_.nodeStyle.titleSize = 18.f;
        grid_->setAutoColumns(165);
        grid_->setSpacing(6, 6);
        grid_->setRowHeight(32);
        scroll_.addChild(grid_);
        canvas_.onSelect = [this](const std::string& id) {
            if (!editor_.document().find(id)) return false;
            showRoom(id);
            return true;
        };
        transcript_.setReadOnly(true);
        command_.setPlaceholder("Type a command, then press Enter");
        command_.OnTextSubmitted.Bind([this](const std::string& text) { submit(text); });
        commands_ = std::make_unique<UIDropdown>("", std::vector<std::string>{"Available actions"}, 0,
            [this](int i, const std::string&) {
                if (!model_.running() && i > 0 && i <= static_cast<int>(actions_.size())) {
                    const auto action = actions_[i - 1];
                    if (static_cast<size_t>(i) <= executableActionCount_)
                        runManual([&] { session_.command(action); });
                    else command_.setText(action);
                }
                commands_->setSelectedIndex(0);
            });
        commands_->setFullWidth(true); commands_->setMaxVisibleItems(8);
        courses_ = std::make_unique<UIDropdown>("", std::vector<std::string>{"Select course"}, 0,
            [this](int index, const auto&) {
                run([&] { selectCourse(index); });
                courses_->setSelectedIndex(courseIndex_);
            });
        goals_ = std::make_unique<UIDropdown>("", std::vector<std::string>{"Select a course first"}, 0, nullptr);
        for (auto* dropdown : {courses_.get(), goals_.get()}) dropdown->setFullWidth(true);
        startGoal_ = std::make_unique<UIButton>("Start Goal", [this] { runManual([this] { startGoal(); }); });
        send_ = std::make_unique<UIButton>("Send", [this] { submit(command_.getText()); });
        exit_ = std::make_unique<UIButton>("World editor", [this] { if (onExit) onExit(); });
        fit_ = std::make_unique<UIButton>("Fit", [this] { canvas_.fitWorld(); });
        mode_ = std::make_unique<UIButton>("Production mode", [this] {
            using GRIM::MMO::ToolExecutionMode;
            const bool useSandbox = session_.toolExecutionMode() == ToolExecutionMode::Production;
            runManual([&] {
                session_.setToolExecutionMode(useSandbox ? ToolExecutionMode::Sandbox : ToolExecutionMode::Production);
                mode_->setText(useSandbox ? "Sandbox mode" : "Production mode");
                showRoom(gridRoom_);
            });
        });
        saveCapture_ = std::make_unique<UIButton>("Save capture", [this] { saveCapture(); });
        runModel_ = std::make_unique<UIButton>("Run Qwen", [this] { toggleModel(); });
        transcriptTab_ = std::make_unique<UIButton>("Transcript", [this] { selectPreview(false); });
        turnsTab_ = std::make_unique<UIButton>("Model turns", [this] { selectPreview(true); });
        selectPreview(false);
        refresh();
    }
    std::function<void()> onExit;
    const GRIM::WorldLab::LiveWorldSession& session() const { return session_; }
    void loadCourses(const GRIM::WorldLab::GoalAccess& access) {
        findGoal_ = access.byId;
        run([&] {
            auto courses = access.registry && findGoal_ ? access.registry().at("courses") : nlohmann::json::array();
            if (!courses.is_array()) throw std::runtime_error("Invalid course registry");
            std::vector<std::string> labels{courses.empty() ? "No courses available" : "Select course"};
            for (const auto& course : courses) labels.push_back(course.at("name").get<std::string>());
            if (courses != courseChoices_) {
                selectCourse(0);
                courseChoices_ = std::move(courses);
            }
            courses_->setItems(labels);
            courses_->setSelectedIndex(courseIndex_);
        });
    }
    void applyProviderUpdates(std::vector<GRIM::MMO::ProviderUpdate> updates) {
        const auto* provider = session_.providerInRoom(gridRoom_);
        const bool refreshGrid = provider && std::any_of(updates.begin(), updates.end(), [&](const auto& update) {
            return update.resources && update.providerId == provider->provider.instance;
        });
        run([&] {
            session_.applyUpdates(std::move(updates));
            if (refreshGrid) showRoom(gridRoom_);
        });
    }

    void update(const InputState& input, float dt, const PanelRect& area, uint64_t panel) {
        if (session_.pollAction()) refresh();
        layout(area);
        if (fitPending_) { canvas_.fitWorld(); fitPending_ = false; }
        const auto clipped = input.clipped(area.origin, area.size);
        for (auto* w : widgets()) w->setPanelID(panel);
        grid_->setPanelID(panel);
        // Dropdowns own popup input before controls beneath them.
        const auto menus = dropdowns();
        const auto open = std::find_if(menus.begin(), menus.end(), [](auto* menu) { return menu->isExpanded(); });
        auto* expanded = open == menus.end() ? nullptr : *open;
        if (expanded) expanded->update(clipped, dt);
        for (auto* menu : menus) if (menu != expanded) menu->update(clipped, dt);
        resourceSplit_.update(clipped, dt);
        layout(area);
        previewSplit_.update(clipped, dt);
        layout(area);
        for (auto* w : widgets())
            if (std::find(menus.begin(), menus.end(), w) == menus.end() && w != &previewSplit_ && w != &resourceSplit_)
                w->update(clipped, dt);
        const auto previousHistorySize = session_.history().size();
        const bool hadModelMenu = model_.turnMenu().has_value();
        const bool wasRunning = model_.running();
        model_.tick(session_);
        if (session_.history().size() != previousHistorySize || hadModelMenu != model_.turnMenu().has_value() ||
            wasRunning != model_.running()) refresh();
        if (showTurns_) turnInspector_.refresh();
        runModel_->setText(model_.running() ? "Stop Qwen" : "Run Qwen");
    }
    void draw(OverlayRenderer& renderer, const PanelRect& area) {
        layout(area);
        renderer.pushClipRect(area.origin, area.size);
        renderer.drawText({area.origin.x + 10, area.origin.y + 12}, "Live System World", UITheme::Colors::TextPrimary, 16);
        canvas_.drawOverlay(renderer, {});
        transcriptTab_->drawOverlay(renderer, {});
        turnsTab_->drawOverlay(renderer, {});
        if (showTurns_) turnInspector_.textArea().drawOverlay(renderer, {});
        else transcript_.drawOverlay(renderer, {});
        previewSplit_.drawOverlay(renderer, {});
        resourceSplit_.drawOverlay(renderer, {});
        renderer.drawText({scroll_.getPosition().x, scroll_.getPosition().y - 18},
            gridTitle_, UITheme::Colors::TextPrimary, 14);
        scroll_.drawOverlay(renderer, {});
        command_.drawOverlay(renderer, {});
        for (auto* b : {send_.get(), exit_.get(), fit_.get(), mode_.get(), saveCapture_.get(), startGoal_.get(), runModel_.get()})
            b->drawOverlay(renderer, {});
        for (auto* dropdown : dropdowns()) dropdown->drawOverlay(renderer, {});
        renderer.drawText({area.origin.x + 10, area.origin.y + 50},
            std::to_string(session_.document().paths.size() - 1) + " providers - " +
            std::to_string(session_.resourceCount()) + " resources", UITheme::Colors::TextMuted, 13);
        const auto& visibleStatus = !captureStatus_.empty() && !session_.actionPending() ? captureStatus_
            : model_.status().empty() ? status_ : model_.status();
        renderer.drawText({area.origin.x + 10, area.origin.y + area.size.y - 22}, visibleStatus, UITheme::Colors::TextMuted, 12);
        if (!session_.navigationPersistenceError().empty())
            renderer.drawText({area.origin.x + 10, area.origin.y + 66},
                "Navigation snapshot: " + session_.navigationPersistenceError(), UITheme::Colors::Warning, 11);
        // Dropdown headers and popup lists have separate render passes. Draw
        // expanded options last so the canvas/transcript cannot cover them.
        for (auto* dropdown : dropdowns()) dropdown->drawExpandedList(renderer, {});
        renderer.popClipRect();
    }
    void hide() {
        if (model_.running()) {
            model_.stop();
            model_.tick(session_);
            refresh();
        }
        for (auto* w : widgets()) w->cancelInput();
        grid_->cancelInput();
        for (auto* dropdown : dropdowns()) dropdown->collapse();
    }
private:
    void selectPreview(bool showModelTurns) {
        using namespace UITheme::Colors;
        showTurns_ = showModelTurns;
        transcriptTab_->setColors(showTurns_ ? WidgetBg : WidgetBgActive, WidgetBgHover, WidgetBgActive);
        turnsTab_->setColors(showTurns_ ? WidgetBgActive : WidgetBg, WidgetBgHover, WidgetBgActive);
        if (showTurns_) {
            transcript_.cancelInput();
            turnInspector_.reloadCaptures();
        } else {
            turnInspector_.textArea().cancelInput();
            for (auto* dropdown : turnInspector_.dropdowns()) {
                dropdown->cancelInput();
                dropdown->collapse();
            }
        }
    }
    class ResourceTile : public UIButton {
    public:
        using UIButton::UIButton;
        void drawOverlay(OverlayRenderer& renderer, const Vec2& panelPos) override {
            renderer.pushClipRect(getPosition(), getSize());
            UIButton::drawOverlay(renderer, panelPos);
            renderer.popClipRect();
        }
    };
    void showRoom(const std::string& id) {
        const bool moved = id != gridRoom_;
        gridRoom_ = id;
        std::vector<const GRIM::MMO::ResourceDescriptor*> resources;
        for (const auto& resource : session_.resourcesInRoom(id))
            if (resource.parent_id.empty()) resources.push_back(&resource);
        std::sort(resources.begin(), resources.end(), [](const auto* a, const auto* b) {
            return std::tie(a->name, a->resource_id) < std::tie(b->name, b->resource_id);
        });
        std::vector<std::pair<std::string, std::string>> tiles;
        for (const auto* item : resources) tiles.emplace_back(item->resource_id, item->name);
        if (!moved && tiles == gridTiles_) return;
        gridTiles_ = std::move(tiles);
        gridTitle_ = session_.document().find(id)->name + "  (" + std::to_string(resources.size()) + " resources)";
        grid_->clearWidgets();
        for (const auto* resource : resources) {
            grid_->addWidget(std::make_shared<ResourceTile>(resource->name, [this, key = resource->resource_id] {
                const auto* group = session_.providerInRoom(gridRoom_);
                if (!group) return;
                for (const auto& item : session_.resourcesInRoom(gridRoom_)) {
                    if (item.resource_id != key) continue;
                    if (item.kind == GRIM::WorldLab::applicationCatalogKind)
                        runManual([&] { session_.command(GRIM::WorldLab::TextWorldCommands::live().format("examine/resource-id", {item.resource_id})); });
                    else transcript_.setText(GRIM::WorldLab::resourceInspectionFeedback({item, group->provider}));
                    transcript_.scrollToTop();
                    break;
                }
            }));
        }
        if (moved) scroll_.scrollTo(0);
    }
    void submit(const std::string& text) {
        const auto first = text.find_first_not_of(" \t\r\n");
        if (first != std::string::npos) {
            const auto last = text.find_last_not_of(" \t\r\n");
            runManual([&] { session_.command(text.substr(first, last - first + 1)); });
        }
        command_.clear();
        command_.setFocused(true);
    }
    template<class F> void run(F operation) {
        try { operation(); refresh(); }
        catch (const std::exception& error) { captureStatus_.clear(); status_ = error.what(); }
    }
    template<class F> void runManual(F operation) {
        if (model_.busy()) return;
        model_.clearStatus();
        run(operation);
    }
    void toggleModel() {
        captureStatus_.clear();
        if (model_.running()) {
            model_.stop();
            model_.tick(session_);
            refresh();
            return;
        }
        model_.clearStatus();
        run([this] {
            if (model_.busy() || session_.actionPending())
                throw std::runtime_error("Wait for the previous model or world action to finish.");
            if (session_.toolExecutionMode() != GRIM::MMO::ToolExecutionMode::Sandbox)
                throw std::runtime_error("Select Sandbox mode before running Qwen.");
            if (courseIndex_ > 0) startGoal();
            else startSandboxDemo();
            model_.start(session_);
        });
    }
    void selectCourse(int index) {
        std::vector<nlohmann::json> choices;
        std::vector<std::string> labels{"Select a course first"};
        if (index > 0) {
            labels.front() = "Select Goal";
            for (const auto& block : courseChoices_.at(index - 1).at("concept_block_ids")) {
                const auto id = block.get<std::string>();
                auto selection = findGoal_(id);
                if (selection.at("source_id") != id) throw std::runtime_error("ConceptBlock lookup returned a different ID");
                if (selection.at("goal").is_null()) continue;
                const auto name = selection.value("name", id);
                labels.push_back(name.empty() ? id : name);
                choices.push_back(std::move(selection));
            }
            if (choices.empty()) labels.front() = "No Goals in this course";
        }
        goals_->collapse();
        goals_->setItems(labels);
        goals_->setSelectedIndex(0);
        goalChoices_ = std::move(choices);
        courseIndex_ = index;
    }
    void startGoal() {
        const int goalIndex = goals_->getSelectedIndex();
        if (goalIndex <= 0) throw std::runtime_error("Select a course and Goal first");
        const auto courseId = courseChoices_.at(courseIndex_ - 1).at("id").get<std::string>();
        const auto& selection = goalChoices_.at(goalIndex - 1);
        const auto profile = GRIM::WorldLab::liveGoalSandboxProfile(profileManifest_, selection.at("source_id").get<std::string>());
        session_.startGoal(courseId, selection, profile);
        resetGoalDisplay();
    }
    void startSandboxDemo() {
        const auto navigation = session_.navigation();
        const auto room = std::find_if(navigation.rooms.begin(), navigation.rooms.end(), [&](const auto& candidate) {
            const auto& resources = session_.resourcesInRoom(candidate.roomId);
            return std::any_of(resources.begin(), resources.end(), [](const auto& resource) {
                return resource.resource_id == "working_directory";
            });
        });
        if (room == navigation.rooms.end())
            throw std::runtime_error("Select a course and Goal. The Qwen demo needs a Sandbox working directory.");
        const GRIM::ConceptBlockGoal goal{
            "Identify the working directory and return to System Hub.",
            {{"End at System Hub (location path /) after inspecting the directory.", std::nullopt},
             {"Report the path from the inspection in the final answer.", std::nullopt}},
            {{"Use room navigation and resource inspection only.", std::nullopt}}
        };
        session_.startGoal("", {
            {"source_id", "live-qwen-sandbox-demo"}, {"name", "Find the working directory"},
            {"prompt", "Enter " + room->path + " and inspect its Working directory resource. "
                       "Then return to System Hub (/) and report the exact directory path you observed."},
            {"goal", GRIM::goalToJson(goal)}
        });
        resetGoalDisplay();
    }
    void resetGoalDisplay() {
        model_.clearTransportTrace();
        command_.clear();
        captureStatus_.clear();
        lastLocation_.clear();
        historySize_ = 0;
    }
    void saveCapture() {
        if (session_.actionPending() || model_.busy()) return;
        try {
            const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
            const auto stem = std::format("capture-{:%Y%m%dT%H%M%S}Z-{}", now, session_.document().environmentId);
            std::filesystem::create_directories(capturesDirectory_);
            std::string filename = stem + ".json";
            const auto tracePath = [&] { return capturesDirectory_ / ("ollama-" + filename); };
            for (unsigned suffix = 2; std::filesystem::exists(capturesDirectory_ / filename) ||
                 std::filesystem::exists(tracePath()); ++suffix)
                filename = stem + "-" + std::to_string(suffix) + ".json";
            const auto path = capturesDirectory_ / filename;

            auto history = nlohmann::json::array();
            for (const auto& entry : session_.history())
                history.push_back({{"action", entry.action}, {"feedback", entry.feedback}, {"state", entry.state}});
            GRIM::WorldLab::saveJsonFile(path, history);
            const auto displayPath = path.u8string();
            captureStatus_ = "Capture saved to " + std::string(displayPath.begin(), displayPath.end());

            try {
                auto turns = model_.transportTrace();
                if (!turns.empty()) {
                    GRIM::WorldLab::saveJsonFile(tracePath(),
                        {{"format", "grim-ollama-transport-trace"}, {"version", 1},
                         {"capture", filename}, {"turns", std::move(turns)}});
                    captureStatus_ += " (Ollama trace saved alongside)";
                    if (showTurns_) turnInspector_.reloadCaptures();
                }
            } catch (const std::exception& error) {
                captureStatus_ += std::string(". Ollama trace save failed: ") + error.what();
            }
        } catch (const std::exception& error) {
            captureStatus_ = std::string("Capture failed: ") + error.what();
        }
    }
    void refresh() {
        if (lastLocation_ != session_.location()) {
            lastLocation_ = session_.location();
            canvas_.selected = lastLocation_;
            showRoom(lastLocation_);
        }
        const auto observation = session_.observation();
        canvas_.setPlayState(observation);
        using GRIM::WorldLab::LiveWorldActionMenu;
        auto menu = model_.running() ? model_.turnMenu().value_or(LiveWorldActionMenu{})
                                     : LiveWorldActionMenu::fromObservation(observation);
        auto actions = std::move(menu.commands);
        executableActionCount_ = actions.size();
        actions.insert(actions.end(), menu.templates.begin(), menu.templates.end());
        if (actions != actions_) {
            actions_ = actions; std::vector<std::string> labels{"Available actions"}; labels.insert(labels.end(), actions.begin(), actions.end());
            commands_->collapse(); commands_->setItems(labels); commands_->setSelectedIndex(0);
        }
        if (historySize_ != session_.history().size()) {
            historySize_ = session_.history().size();
            // Show newest entries first while retaining the full chronological session history.
            std::string text;
            for (auto it = session_.history().rbegin(); it != session_.history().rend(); ++it) {
                text += "> " + it->action + "\n";
                const auto roomPath = it->state.value("location_path", std::string{});
                if (!roomPath.empty()) text += "Room: " + roomPath + "\n";
                text += it->feedback + "\n\n";
            }
            transcript_.setText(text); transcript_.scrollToTop();
        }
        status_ = session_.actionPending() ? "Running world action..." : "Session active. Tools and resources update live.";
    }
    std::vector<UIDropdown*> dropdowns() {
        std::vector<UIDropdown*> controls{courses_.get(), goals_.get(), commands_.get()};
        if (showTurns_) {
            const auto modelControls = turnInspector_.dropdowns();
            controls.insert(controls.end(), modelControls.begin(), modelControls.end());
        }
        return controls;
    }
    std::vector<Widget*> widgets() {
        const auto menus = dropdowns();
        std::vector<Widget*> controls(menus.begin(), menus.end());
        const auto page = showTurns_ ? &turnInspector_.textArea() : &transcript_;
        controls.insert(controls.end(), {startGoal_.get(), send_.get(), exit_.get(), fit_.get(), mode_.get(), saveCapture_.get(), runModel_.get(),
                transcriptTab_.get(), turnsTab_.get(), &command_, page, &canvas_, &scroll_, &previewSplit_, &resourceSplit_});
        return controls;
    }
    static void place(Widget& w, float x, float y, float width, float height = 28) {
        w.setPosition(x, y); w.setSize(std::max(1.f, width), std::max(1.f, height));
    }
    void layout(const PanelRect& a) {
        const float x = a.origin.x + 10, y = a.origin.y, w = a.size.x - 20;
        place(*exit_, x + w - 120, y + 6, 120);
        place(*mode_, x + w - 270, y + 6, 140);
        place(*saveCapture_, x + w - 120, y + 42, 120);
        place(*runModel_, x + w - 230, y + 42, 100);
        const float selectionWidth = (w - 120) / 2;
        place(*courses_, x, y + 80, selectionWidth);
        place(*goals_, x + selectionWidth + 10, y + 80, selectionWidth);
        place(*startGoal_, x + w - 100, y + 80, 100);
        place(*commands_, x, y + 116, w - 65); place(*fit_, x + w - 55, y + 116, 55);
        place(command_, x, y + 152, w - 75); place(*send_, x + w - 65, y + 152, 65);
        const float height = std::max(0.f, a.size.y - 216);
        resourceSplit_.setPosition(x, y + 190);
        resourceSplit_.setSize(std::max(0.f, w), height);
        resourceSplit_.setMinimumSizes(140, 100);
        resourceSplit_.setDefaultSecondSize(height * .40f);
        const auto preview = resourceSplit_.firstRect(), resources = resourceSplit_.secondRect();
        previewSplit_.setPosition(preview.origin);
        previewSplit_.setSize(preview.size);
        previewSplit_.setMinimumSizes(160, 200);
        previewSplit_.setDefaultSecondSize(std::max(0.f, w - 12) * .55f);
        const auto map = previewSplit_.firstRect(), viewer = previewSplit_.secondRect();
        canvas_.setPosition(map.origin); canvas_.setSize(map.size);
        auto page = viewer;
        if (w >= 660) {
            place(*transcriptTab_, x + 172, y + 6, 98);
            place(*turnsTab_, x + 276, y + 6, 108);
        } else {
            const float tabWidth = (viewer.size.x - 6) / 2;
            place(*transcriptTab_, viewer.origin.x, viewer.origin.y, tabWidth, 26);
            place(*turnsTab_, viewer.origin.x + tabWidth + 6, viewer.origin.y, tabWidth, 26);
            page.origin.y += 30;
            page.size.y = std::max(1.f, page.size.y - 30);
        }
        if (showTurns_) turnInspector_.layout(page.origin, page.size);
        else { transcript_.setPosition(page.origin); transcript_.setSize(page.size); }
        scroll_.setPosition(resources.origin.x, resources.origin.y + std::min(22.f, resources.size.y));
        scroll_.setSize(resources.size.x, std::max(0.f, resources.size.y - 22));
        grid_->setSize(std::max(1.f, w - 16), scroll_.getSize().y);
        grid_->layout();
        const float content = grid_->getContentHeight();
        grid_->setSize(std::max(1.f, w - 16), std::max(content, scroll_.getSize().y));
        scroll_.setContentHeight(content);
    }
    GRIM::WorldLab::LiveWorldSession session_;
    GRIM::WorldLab::LiveWorldModelRun model_;
    std::filesystem::path capturesDirectory_, profileManifest_;
    UILiveWorldTurns turnInspector_;
    GRIM::WorldLab::Editor editor_;
    UIWorldCanvas canvas_{editor_};
    UISplitPane previewSplit_{UISplitPane::Axis::Horizontal};
    UISplitPane resourceSplit_{UISplitPane::Axis::Vertical};
    UITextArea transcript_{"", "", {}};
    UIInputBox command_;
    UIScrollBox scroll_;
    std::shared_ptr<UIGrid> grid_ = std::make_shared<UIGrid>();
    std::string gridRoom_, gridTitle_, lastLocation_;
    std::vector<std::pair<std::string, std::string>> gridTiles_;
    std::unique_ptr<UIDropdown> courses_, goals_, commands_;
    std::unique_ptr<UIButton> startGoal_, send_, exit_, fit_, mode_, saveCapture_, runModel_;
    std::unique_ptr<UIButton> transcriptTab_, turnsTab_;
    std::function<nlohmann::json(const std::string&)> findGoal_;
    nlohmann::json courseChoices_ = nlohmann::json::array();
    std::vector<nlohmann::json> goalChoices_;
    int courseIndex_ = 0;
    std::vector<std::string> actions_;
    size_t executableActionCount_ = 0;
    size_t historySize_ = 0;
    bool fitPending_ = true, showTurns_ = false;
    std::string status_, captureStatus_;
};

#include "model_workspace_services.hpp"
#include "resources.hpp"
#include "ai/grim_text_server_manager.hpp"
#include "bootstrap/dataset_bootstrap.hpp"

extern GRIM::MMO::ModelLoader* g_modelLoader;
extern GRIM::MMO::ResourceSignal* g_resourceSignal;

namespace GRIM::UI {
MMO::ModelLoader* modelWorkspaceLoader() { return g_modelLoader; }
MMO::ResourceSignal* modelWorkspaceResources() { return g_resourceSignal; }
nlohmann::json modelWorkspaceConfig() { return aiConfig; }
std::string modelWorkspaceServerURL() { return GRIMTextServerManager::getInstance().getServerURL(); }
WorldLab::GoalAccess modelWorkspaceGoalAccess() {
    const auto catalog = DataCollection::runtimeDatasetCatalog();
    return {[catalog]{return catalog->curriculumRegistry();},
            [catalog](const std::string& id){return catalog->conceptBlock(id);}};
}
}

#pragma once

#include "application_catalog.hpp"
#include <memory>
#include <string_view>

namespace GRIM::Applications {
std::shared_ptr<Catalog> sandboxCatalog(std::string_view drivesRoot);
void clearSandboxCatalogs();
}

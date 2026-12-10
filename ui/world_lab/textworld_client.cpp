#include "textworld_client.hpp"
#include "sandbox_profile.hpp"
#include "world_observation.hpp"
#include "world_tool_dispatch.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <thread>
#include <stdexcept>
#include <cstdlib>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
extern char** environ;
#endif

namespace GRIM::WorldLab {
namespace fs = std::filesystem;
using namespace std::chrono_literals;
namespace {
nlohmann::json failure(const std::string& message) { return {{"ok",false},{"error",message},{"transport_error",true}}; }

std::optional<nlohmann::json> readPublishedResponse(const fs::path& path) {
    if (!fs::exists(path)) return {};
    const auto size = fs::file_size(path);
    if (size > 16 * 1024 * 1024) throw std::runtime_error("TextWorld response exceeds 16 MB");
    // Wait for Docker Desktop's bind mount to expose the renamed file's contents.
    if (size == 0) return {};
    std::ifstream input(path, std::ios::binary);
    std::string data(static_cast<size_t>(size), '\0');
    if (!input.read(data.data(), static_cast<std::streamsize>(size))) return {};
    return nlohmann::json::parse(data);
}

fs::path workerDirectory() {
#ifdef _WIN32
    wchar_t executable[32768];const auto length=GetModuleFileNameW(nullptr,executable,32768);
    fs::path executableDirectory=length?fs::path(executable).parent_path():fs::current_path();
#else
#if defined(__APPLE__)
    uint32_t size=0;
    _NSGetExecutablePath(nullptr,&size);
    std::vector<char> executable(size);
    if(_NSGetExecutablePath(executable.data(),&size)!=0)throw std::runtime_error("Cannot resolve the GRIM executable path");
    fs::path executableDirectory=fs::canonical(executable.data()).parent_path();
#else
    fs::path executableDirectory=fs::canonical("/proc/self/exe").parent_path();
#endif
#endif
    for(auto root:{fs::current_path(),executableDirectory}) {
        for(int depth=0;depth<10 && !root.empty();++depth,root=root.parent_path()) {
            auto candidate=root/"scripts/textworld";
            if(fs::exists(candidate/"world_worker.py"))return fs::canonical(candidate);
        }
    }
    throw std::runtime_error("Cannot find scripts/textworld/world_worker.py from the application or working directory.");
}
#ifdef _WIN32
std::wstring quote(const std::wstring& value) {
    std::wstring out=L"\"";size_t slashes=0;
    for(wchar_t c:value) {
        if(c==L'\\'){++slashes;continue;}
        out.append(c==L'"'?slashes*2+1:slashes,L'\\');slashes=0;out+=c;
    }
    out.append(slashes*2,L'\\');return out+L'"';
}
fs::path dockerPath() {
    wchar_t found[32768];
    if(SearchPathW(nullptr,L"docker.exe",nullptr,32768,found,nullptr))return found;
    wchar_t* programFiles=nullptr;size_t count=0;
    _wdupenv_s(&programFiles,&count,L"ProgramFiles");
    fs::path root=programFiles?programFiles:L"C:\\Program Files";std::free(programFiles);
    auto path=root/L"Docker/Docker/resources/bin/docker.exe";
    if(fs::exists(path))return path;
    throw std::runtime_error("Docker Desktop was not found. Start Docker with Linux containers and use the existing TextWorld image.");
}
// Restrict inherited handles to the explicitly supplied log and NUL streams.
HANDLE launch(const fs::path& executable,const std::vector<std::wstring>& arguments,const fs::path& log) {
    SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES),nullptr,TRUE};
    HANDLE output=CreateFileW(log.c_str(),FILE_APPEND_DATA,FILE_SHARE_READ|FILE_SHARE_WRITE,&security,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
    HANDLE input=CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&security,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(output==INVALID_HANDLE_VALUE || input==INVALID_HANDLE_VALUE) {
        if(output!=INVALID_HANDLE_VALUE)CloseHandle(output);if(input!=INVALID_HANDLE_VALUE)CloseHandle(input);
        throw std::runtime_error("Cannot open TextWorld process streams");
    }
    STARTUPINFOEXW startup{};startup.StartupInfo.cb=sizeof(startup);
    startup.StartupInfo.dwFlags=STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput=input;startup.StartupInfo.hStdOutput=output;startup.StartupInfo.hStdError=output;
    SIZE_T bytes=0;InitializeProcThreadAttributeList(nullptr,1,0,&bytes);
    std::vector<unsigned char> attributes(bytes);
    startup.lpAttributeList=reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
    bool initialized=InitializeProcThreadAttributeList(startup.lpAttributeList,1,0,&bytes)!=FALSE;
    HANDLE inherited[]={input,output};
    bool configured=initialized && UpdateProcThreadAttribute(startup.lpAttributeList,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,inherited,sizeof(inherited),nullptr,nullptr);
    std::wstring command=quote(executable.wstring());for(const auto& arg:arguments)command+=L" "+quote(arg);
    PROCESS_INFORMATION process{};
    bool created=configured && CreateProcessW(executable.c_str(),command.data(),nullptr,nullptr,TRUE,CREATE_NO_WINDOW|EXTENDED_STARTUPINFO_PRESENT,nullptr,nullptr,&startup.StartupInfo,&process);
    const auto error=GetLastError();
    if(initialized)DeleteProcThreadAttributeList(startup.lpAttributeList);
    CloseHandle(input);CloseHandle(output);
    if(!created)throw std::runtime_error("Cannot launch Docker (Windows error "+std::to_string(error)+")");
    CloseHandle(process.hThread);return process.hProcess;
}
#else
fs::path dockerPath() {
    const char* path=std::getenv("PATH");
    if(path) {
        std::string paths(path);
        for(size_t begin=0;begin<=paths.size();) {
            const auto end=paths.find(':',begin);
            const auto directory=paths.substr(begin,end==std::string::npos?std::string::npos:end-begin);
            const auto candidate=fs::path(directory.empty()?".":directory)/"docker";
            if(access(candidate.c_str(),X_OK)==0)return fs::canonical(candidate);
            if(end==std::string::npos)break;
            begin=end+1;
        }
    }
#if defined(__APPLE__)
    const fs::path desktopDocker="/Applications/Docker.app/Contents/Resources/bin/docker";
    if(access(desktopDocker.c_str(),X_OK)==0)return desktopDocker;
#endif
    throw std::runtime_error("Docker was not found. Install and start Docker Desktop, then build the existing grim-textworld:1.7.0 image.");
}
pid_t launch(const fs::path& executable,const std::vector<std::string>& arguments,const fs::path& log) {
    const int output=open(log.c_str(),O_WRONLY|O_CREAT|O_APPEND,0600);
    const int input=open("/dev/null",O_RDONLY);
    if(output<0 || input<0) {
        if(output>=0)close(output);
        if(input>=0)close(input);
        throw std::runtime_error("Cannot open TextWorld process streams");
    }

    posix_spawn_file_actions_t actions;
    if(posix_spawn_file_actions_init(&actions)!=0) {
        close(input);close(output);
        throw std::runtime_error("Cannot initialize TextWorld process actions");
    }
    posix_spawn_file_actions_adddup2(&actions,input,STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&actions,output,STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions,output,STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions,input);
    posix_spawn_file_actions_addclose(&actions,output);

    std::vector<std::string> storage{executable.string()};
    storage.insert(storage.end(),arguments.begin(),arguments.end());
    std::vector<char*> argv;
    argv.reserve(storage.size()+1);
    for(auto& argument:storage)argv.push_back(argument.data());
    argv.push_back(nullptr);

    pid_t process=-1;
    const int error=posix_spawn(&process,executable.c_str(),&actions,nullptr,argv.data(),environ);
    posix_spawn_file_actions_destroy(&actions);
    close(input);close(output);
    if(error!=0)throw std::runtime_error("Cannot launch Docker (POSIX error "+std::to_string(error)+")");
    return process;
}
#endif
}
struct TextWorldClient::Impl {
    std::future<nlohmann::json> pending;
    std::atomic<bool> cancelled{false};
    bool stopping=false; // Caller-thread state, independent of future readiness.
    unsigned sequence=0;
    std::set<std::string> resourceCatalogBindings;
    std::map<std::string, nlohmann::json> resourceCatalogPages;
    std::map<std::string, AuthoredResourceReference> authoredBindings;
    std::vector<MMO::RegisteredResource> observedEntities;
    fs::path directory,docker, stagedProfileName;
    std::optional<ProviderSandbox> providerSandbox;
    MMO::ToolExecutionMode workerMode = MMO::ToolExecutionMode::Production;
    bool directoryOwned=false;
#ifdef _WIN32
    std::wstring container;
    HANDLE process=nullptr;
#else
    std::string container;
    pid_t process=-1;
#endif
    std::string diagnostics() const {
        std::ifstream in(directory/"worker.log",std::ios::binary);
        std::string text;
        if(in){in.seekg(0,std::ios::end);auto size=in.tellg();in.seekg(size>4096?size-std::streamoff(4096):std::streampos(0));text.assign(std::istreambuf_iterator<char>(in),{});}
        return text;
    }
    void shutdown() noexcept {
        resourceCatalogBindings.clear();
        resourceCatalogPages.clear();
        authoredBindings.clear();
        observedEntities.clear();
        try {
#ifdef _WIN32
            if(directoryOwned) {std::ofstream stop(directory/"stop");}
            if(process && WaitForSingleObject(process,500)==WAIT_TIMEOUT) {
                try {
                    HANDLE remove=launch(docker,{L"rm",L"-f",container},directory/"worker.log");
                    if(WaitForSingleObject(remove,5000)==WAIT_TIMEOUT)TerminateProcess(remove,1);
                    CloseHandle(remove);
                }catch(...){/* Still close the CLI and leave the worker's stop marker. */}
                if(WaitForSingleObject(process,1000)==WAIT_TIMEOUT)TerminateProcess(process,1);
            }
            if(process){CloseHandle(process);process=nullptr;}
#else
            if(directoryOwned) {std::ofstream stop(directory/"stop");}
            if(process>0) {
                int status=0;
                if(waitpid(process,&status,WNOHANG)==0) {
                    try {
                        const pid_t remove=launch(docker,{"rm","-f",container},directory/"worker.log");
                        const auto deadline=std::chrono::steady_clock::now()+5s;
                        while(waitpid(remove,&status,WNOHANG)==0 && std::chrono::steady_clock::now()<deadline)
                            std::this_thread::sleep_for(25ms);
                        if(waitpid(remove,&status,WNOHANG)==0) {
                            kill(remove,SIGKILL);
                            waitpid(remove,&status,0);
                        }
                    }catch(...){/* Still stop the worker and leave its stop marker. */}
                    if(waitpid(process,&status,WNOHANG)==0) {
                        kill(process,SIGTERM);
                        const auto deadline=std::chrono::steady_clock::now()+1s;
                        while(waitpid(process,&status,WNOHANG)==0 && std::chrono::steady_clock::now()<deadline)
                            std::this_thread::sleep_for(25ms);
                        if(waitpid(process,&status,WNOHANG)==0) {
                            kill(process,SIGKILL);
                            waitpid(process,&status,0);
                        }
                    }
                }
                process=-1;
            }
#endif
            // Remove only this client's exclusively created temporary session.
            if(directoryOwned && fs::equivalent(directory.parent_path(),fs::temp_directory_path()) &&
               directory.filename().wstring().find(L"grim-world-session-")==0) {
                std::error_code error;fs::remove_all(directory,error);
            }
            directory.clear();directoryOwned=false;
        }catch(...){/* Destruction/cancellation must not throw. */}
    }
    void stageSandboxProfile() {
        const auto selected = providerSandbox && !providerSandbox->profile.empty()
            ? providerSandbox->profile : configuredSandboxProfile();
        const auto profile = fs::canonical(selected);
        copySandboxProfile(directory / "profile", profile);
        stagedProfileName = profile.filename();
    }

    void start(MMO::ToolExecutionMode mode) {
        if (providerSandbox && mode != MMO::ToolExecutionMode::Sandbox)
            throw std::logic_error("A provider-room session requires Sandbox execution");
        if (mode != workerMode) shutdown();
        workerMode = mode;
#ifdef _WIN32
        if(process) {
            if(WaitForSingleObject(process,0)==WAIT_TIMEOUT)return;
            const auto reason=diagnostics();shutdown();
            throw std::runtime_error("TextWorld worker exited; compile again. "+reason);
        }
        docker=dockerPath();const auto source=workerDirectory();
        container=L"grim-world-session-"+std::to_wstring(GetCurrentProcessId())+L"-"+std::to_wstring(std::chrono::steady_clock::now().time_since_epoch().count());
        directory=fs::temp_directory_path()/container;
        if(!fs::create_directory(directory))throw std::runtime_error("Cannot create TextWorld session directory");
        directoryOwned=true;
        if (mode == MMO::ToolExecutionMode::Sandbox) stageSandboxProfile();
        // --mount CSV syntax cannot represent an unescaped comma in these paths.
        if(source.wstring().find(L',')!=std::wstring::npos || directory.wstring().find(L',')!=std::wstring::npos)
            throw std::runtime_error("TextWorld mount paths cannot contain commas");
        process=launch(docker,{L"run",L"--rm",L"--pull",L"never",L"--network",L"none",L"--name",container,
            L"--mount",L"type=bind,source="+source.wstring()+L",target=/worker,readonly",
            L"--mount",L"type=bind,source="+directory.wstring()+L",target=/session",
            L"grim-textworld:1.7.0",L"python",L"-u",L"/worker/world_worker.py",L"--session",L"/session"},directory/"worker.log");
#else
        if(process>0) {
            int status=0;
            if(waitpid(process,&status,WNOHANG)==0)return;
            const auto reason=diagnostics();shutdown();
            throw std::runtime_error("TextWorld worker exited; compile again. "+reason);
        }
        docker=dockerPath();const auto source=workerDirectory();
        container="grim-world-session-"+std::to_string(getpid())+"-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        directory=fs::temp_directory_path()/container;
        if(!fs::create_directory(directory))throw std::runtime_error("Cannot create TextWorld session directory");
        directoryOwned=true;
        if (mode == MMO::ToolExecutionMode::Sandbox) stageSandboxProfile();
        if(source.string().find(',')!=std::string::npos || directory.string().find(',')!=std::string::npos)
            throw std::runtime_error("TextWorld mount paths cannot contain commas");
        const pid_t probe=launch(docker,{"info","--format","{{.ServerVersion}}"},directory/"worker.log");
        int probeStatus=0;
        const auto probeDeadline=std::chrono::steady_clock::now()+10s;
        while(waitpid(probe,&probeStatus,WNOHANG)==0 && std::chrono::steady_clock::now()<probeDeadline)
            std::this_thread::sleep_for(25ms);
        if(waitpid(probe,&probeStatus,WNOHANG)==0) {
            kill(probe,SIGKILL);
            waitpid(probe,&probeStatus,0);
            throw std::runtime_error("Docker daemon did not respond within 10 seconds. Start Docker Desktop and wait until it reports that Docker is running.");
        }
        if(!WIFEXITED(probeStatus) || WEXITSTATUS(probeStatus)!=0)
            throw std::runtime_error("Docker daemon is unavailable. Start Docker Desktop and wait until it reports that Docker is running. "+diagnostics());
        process=launch(docker,{"run","--rm","--pull","never","--network","none","--name",container,
            "--mount","type=bind,source="+source.string()+",target=/worker,readonly",
            "--mount","type=bind,source="+directory.string()+",target=/session",
            "grim-textworld:1.7.0","python","-u","/worker/world_worker.py","--session","/session"},directory/"worker.log");
#endif
    }
    nlohmann::json exchange(nlohmann::json& request, std::chrono::steady_clock::time_point deadline) {
        const auto requestId = ++sequence;
        request["id"] = requestId;
        request["protocol"] = 2;
        const auto body = request.dump();
        if (body.size() > 16 * 1024 * 1024) throw std::runtime_error("World request exceeds 16 MB");
        if (cancelled) throw std::runtime_error("TextWorld request cancelled");
        if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("TextWorld request timed out after 120 seconds");
        {
            std::ofstream out(directory / "request.tmp", std::ios::binary);
            out << body;
            out.close();
            if (!out) throw std::runtime_error("Cannot write TextWorld request");
        }
        fs::rename(directory / "request.tmp", directory / "request.json");
        for (;;) {
            if (cancelled) throw std::runtime_error("TextWorld request cancelled");
            if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("TextWorld request timed out after 120 seconds");
            const auto response = directory / "response.json";
            if (auto pending = readPublishedResponse(response)) {
                fs::remove(response);
                if (pending->at("protocol") != 2 || pending->at("id") != requestId)
                    throw std::runtime_error("TextWorld response ID/protocol mismatch");
                return std::move(*pending);
            }
#ifdef _WIN32
            if (WaitForSingleObject(process, 0) != WAIT_TIMEOUT) throw std::runtime_error("TextWorld worker stopped. " + diagnostics());
#else
            int status = 0;
            if (waitpid(process, &status, WNOHANG) != 0) {
                process = -1;
                throw std::runtime_error("TextWorld worker stopped. " + diagnostics());
            }
#endif
            std::this_thread::sleep_for(30ms);
        }
    }

    nlohmann::json execute(nlohmann::json request, MMO::ToolExecutionMode mode) {
        try {
            start(mode);
            const bool sandbox = mode == MMO::ToolExecutionMode::Sandbox;
            request["tool_execution_mode"] = static_cast<unsigned>(mode);
            uint64_t toolRevision = 0;
            auto toolIds = nlohmann::json::array();
            auto verbs = MMO::ToolRegistry::instance().getRegisteredTools(&toolRevision, mode);
            if (providerSandbox) {
                std::erase_if(verbs, [&](const auto& tool) {
                    const auto& providers = providerSandbox->providers;
                    return std::find(providers.begin(), providers.end(), tool.provider.instance) == providers.end();
                });
                request["provider_sandbox"] = true;
            }
            for (const auto& tool : verbs)
                if (sandbox || tool.isWorldVerb()) toolIds.push_back(tool.tool_id);
            request["host_action_tools"] = toolIds;
            request["catalog_tools"] = sandbox && !providerSandbox ? nlohmann::json::array() : toolIds;
            if(request.value("op",std::string{})=="step" && request.contains("command") && request["command"].is_string()) {
                auto command=request.at("command").get<std::string>();
                const auto first=command.find_first_not_of(" \t");
                if(first!=std::string::npos)command=command.substr(first,command.find_last_not_of(" \t")-first+1);
                request["command"]=std::move(command);
            }
            request["observation_providers"] = sandbox ? nlohmann::json::array()
                : nlohmann::json::array({"tool_catalog","tool_details",applicationCatalogId});
            if (providerSandbox) request["observation_providers"] = {"tool_catalog", "tool_details"};
            const auto deadline = std::chrono::steady_clock::now() + 120s;
            auto result = exchange(request, deadline);
            const auto requestId = request.at("id").get<uint64_t>();
            if(result.value("ok",false) && result.contains("result") && result["result"].contains("state")) {
                auto& state=result["result"]["state"];
                const auto op = request.at("op").get<std::string>();
                if (sandbox) {
                    if (state.contains("host_action_request")) {
                        const auto command = state.at("host_action_request").at("command").get<std::string>();
                        state.erase("host_action_request");
                        const auto verb = std::find_if(verbs.begin(), verbs.end(), [&](const auto& tool) {
                            return tool.tool_id == worldVerbId(command);
                        });
                        if (op != "step" || request.at("command") != command || verb == verbs.end())
                            throw std::runtime_error("Unsolicited Sandbox action request");
                        if (cancelled) throw std::runtime_error("TextWorld request cancelled");
                        const auto root = (directory / "profile" / "drives").u8string();
                        auto action = WorldToolDispatch::execute(command, requestId,
                            toolRevision, {}, verb->provider.instance, mode, std::string(root.begin(), root.end()));
                        if (const auto effects = action.find("effects"); effects != action.end() &&
                                !(effects->is_array() && effects->empty())) {
                            try {
                                auto completion = request;
                                completion["op"] = "complete_host_action";
                                completion.erase("command");
                                completion["action_id"] = requestId;
                                completion["effects"] = *effects;
                                auto evaluated = exchange(completion, deadline);
                                if (!evaluated.value("ok", false))
                                    throw std::runtime_error(evaluated.value("error", std::string("Effect evaluation failed")));
                                auto& evaluatedState = evaluated.at("result").at("state");
                                if (!evaluatedState.is_object())
                                    throw std::runtime_error("Invalid TextWorld completion state");
                                state = std::move(evaluatedState);
                            } catch (const std::exception& error) {
                                // The provider finished. Keep its receipt for inspection even if
                                // evaluation failed, and let the session invalidate the attempt.
                                applyHostActionObservation(state, std::move(action));
                                result["ok"] = false;
                                result["transport_error"] = true;
                                result["error"] = std::string("TextWorld could not confirm provider effects: ") + error.what();
                                shutdown();
                                return result;
                            }
                        }
                        applyHostActionObservation(state, std::move(action));
                    }
                    if (providerSandbox) {
                        std::vector<MMO::ToolDescriptor> catalog(verbs.begin(), verbs.end());
                        resolveToolCatalogObservation(state, std::span<const MMO::ToolDescriptor>{catalog}, mode);
                        const auto profile = stagedProfileName.u8string();
                        state["sandbox_profile"] = std::string(profile.begin(), profile.end());
                        state["sandbox_instance_id"] = directory.filename().string();
                        if (!state.at("done").get<bool>()) {
                            const auto actions = worldActionCommands(verbs, {}, {}, mode);
                            auto& commands = state.at("admissible_commands");
                            for (const auto& action : actions) commands.push_back(action);
                            state["world_action_templates"] = worldValueActionUsages(verbs, mode);
                        }
                        return result;
                    }
                    auto templates = nlohmann::json::array();
                    for (const auto& tool : verbs) {
                        if (tool.world_value_optional) templates.push_back(tool.tool_id);
                        templates.push_back(tool.usage);
                    }
                    state["world_action_templates"] = std::move(templates);
                    return result;
                }
                if (op == "compile") {
                    authoredBindings = authoredResourceBindings(request.at("document"));
                    resourceCatalogBindings.clear();
                    for (const auto& entity : request.at("document").at("entities"))
                        if (entity.value("open_provider", std::string{}) == applicationCatalogId)
                            resourceCatalogBindings.insert(entity.at("id").get<std::string>());
                }
                if (op == "compile" || op == "reset" || op == "start_episode") {
                    resourceCatalogPages.clear();
                    observedEntities.clear();
                }
                const auto visible = resolveResourceCatalogObservation(state, resourceCatalogBindings, resourceCatalogPages);
                resolveToolCatalogObservation(state);
                const auto authored = resolveAuthoredResources(state, authoredBindings);
                auto entities = resourceCatalogEntities(resourceCatalogPages);
                entities.insert(entities.end(), authored.begin(), authored.end());
                if(state.contains("host_action_request")) {
                    const auto command=state.at("host_action_request").at("command").get<std::string>();
                    state.erase("host_action_request");
                    if(request.at("op")!="step" || request.at("command")!=command)
                        throw std::runtime_error("Unsolicited host action request");
                    if(cancelled)throw std::runtime_error("TextWorld request cancelled");
                    std::erase_if(observedEntities, [&](const auto& observed) {
                        return std::none_of(entities.begin(), entities.end(), [&](const auto& current) {
                            return sameWorldResource(observed, current);
                        });
                    });
                    applyHostActionObservation(state,
                        WorldToolDispatch::execute(command, requestId, toolRevision, observedEntities));
                    discardChangedCatalogPages(resourceCatalogPages);
                    entities = resourceCatalogEntities(resourceCatalogPages);
                    entities.insert(entities.end(), authored.begin(), authored.end());
                    if(cancelled)throw std::runtime_error("TextWorld request cancelled");
                }
                projectResourceCatalogActions(state, visible, resourceCatalogPages, verbs, entities);
                observedEntities = std::move(entities);
            }
            return result;
        }catch(const std::exception& error){const auto message=std::string(error.what());shutdown();return failure(message);}
    }
};
TextWorldClient::TextWorldClient():impl_(std::make_unique<Impl>()){}
TextWorldClient::TextWorldClient(ProviderSandbox sandbox) : TextWorldClient() {
    impl_->providerSandbox = std::move(sandbox);
}
TextWorldClient::~TextWorldClient(){impl_->cancelled=true;if(impl_->pending.valid())impl_->pending.wait();impl_->shutdown();}
bool TextWorldClient::busy() const{return impl_->pending.valid();}
bool TextWorldClient::begin(nlohmann::json request, MMO::ToolExecutionMode mode) {
    if(busy())return false;
    impl_->cancelled=false;
    impl_->pending=std::async(std::launch::async,[this,request=std::move(request),mode]()mutable{
        return impl_->execute(std::move(request),mode);
    });
    return true;
}
std::optional<nlohmann::json> TextWorldClient::poll() {
    if(!busy() || impl_->pending.wait_for(0ms)!=std::future_status::ready)return {};
    auto result=impl_->pending.get();
    impl_->stopping=false;
    return result;
}
void TextWorldClient::stop() {
    if(impl_->stopping)return;
    impl_->stopping=true;
    impl_->cancelled=true;
    // Drain and discard even a ready, unconsumed response. Cleanup must complete
    // without another UI poll (the user may have switched to the live world).
    auto previous=std::move(impl_->pending);
    impl_->pending=std::async(std::launch::async,[this,previous=std::move(previous)]()mutable{
        if(previous.valid())try{(void)previous.get();}catch(...){}
        impl_->shutdown();
        return nlohmann::json{{"ok",true},{"result",{{"stopped",true}}}};
    });
}
}

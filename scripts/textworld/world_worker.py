"""World Lab's TextWorld 1.7 adapter and single-session file-mailbox worker.

Only the session directory is writable. No GRIM/model/runtime code is imported.
Requests and responses are published by rename so partial JSON is never consumed.
"""
import argparse
import json
import re
import time
import traceback
from enum import IntEnum
from pathlib import Path
from action_catalog import NEXT_CATALOG, action_catalog
from goal_evaluator import BoundGoal, Episode, GoalError, identity, SEMANTICS
from path_navigation import ENTER_CHILD, GO_PARENT, PathNavigation, path_knowledge_base
from sandbox_profile import profile_world

TYPES = {"room": "r", "object": "o", "key": "k", "container": "c",
         "supporter": "s", "food": "f"}
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
PORTABLE = {"object", "key", "food"}
MAX_BYTES = 16 * 1024 * 1024


class ToolExecutionMode(IntEnum):
    """Tool execution modes shared with MMO/Core/ToolExecutionMode.hpp."""

    Production = 0
    Sandbox = 1


class WorldError(ValueError):
    def __init__(self, message, entity_id=""):
        super().__init__(message)
        self.entity_id = entity_id


def need(ok, message, entity_id=""):
    if not ok:
        raise WorldError(message, entity_id)


def game_text(value, entity_id, name=False):
    # TextWorld embeds these strings in Inform source, including room identifiers.
    # Reject Inform substitutions/source delimiters rather than silently altering text.
    need(isinstance(value, str), "Expected text", entity_id)
    need(not any(c in value for c in '"[]\\\r\n\x00'),
         'Names/descriptions cannot contain quotes, brackets, backslashes or line breaks.', entity_id)
    if name:
        need(bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9 -]{0,79}", value)),
             "Playable names must start with a letter and use letters, digits, spaces or hyphens (80 characters max).", entity_id)
    return value


def build_world(document):
    import textworld

    need(textworld.__version__ == "1.7.0", "World Lab requires TextWorld 1.7.0")
    need(document.get("format") == "grim-world" and document.get("version") in (1, 2, 3, 4), "Unsupported world format")
    navigation = PathNavigation(document)
    need(document.get("version") != 4 or navigation.rooms, "Version-4 worlds require path navigation")
    if navigation.rooms:
        need(not any(field in document for field in ("objective", "solution", "win_conditions", "fail_conditions")),
             "Path worlds store Goals and solutions separately")
    entities = document.get("entities", [])
    passages = document.get("passages", [])
    need(isinstance(entities, list) and 0 < len(entities) <= 1000, "Playable worlds support 1-1000 entities")
    need(isinstance(passages, list) and len(passages) <= 2000, "Too many passages")
    source = {}
    names = set()
    for e in entities:
        ident = e["id"]
        need(isinstance(ident, str) and ident and ident not in source, "Duplicate/invalid entity ID", str(ident))
        need(e["kind"] in TYPES, "Unsupported entity kind", ident)
        need("examine_provider" not in e, "Use open_provider on a container for catalog observations", ident)
        provider = e.get("open_provider", "")
        need(provider == "" or (provider in ("tool_catalog", "application_catalog") and e["kind"] == "container"),
             "Unsupported container open provider", ident)
        name = game_text(e["name"], ident, True)
        game_text(e.get("description", ""), ident)
        need(name.casefold() not in names, "Playable entity names must be unique", ident)
        names.add(name.casefold())
        source[ident] = e
    need(document.get("spawn") in source and source[document["spawn"]]["kind"] == "room", "Select a player-start room")
    options = textworld.GameOptions()
    options.seeds = 1234
    if navigation.rooms:
        options.kb = path_knowledge_base()
    maker = textworld.GameMaker(options)
    mapped = {}
    for ident, e in source.items():
        mapped[ident] = maker.new(type=TYPES[e["kind"]], name=e["name"], desc=e.get("description") or None)
    for ident, e in source.items():
        if e["kind"] == "room":
            need(not e.get("parent"), "A room cannot be inside another entity", ident)
            continue
        parent = source.get(e.get("parent"))
        need(parent is not None and parent["kind"] in ("room", "container", "supporter"), "Invalid object location", ident)
        need(e["kind"] in PORTABLE or parent["kind"] == "room",
             "TextWorld containers/supporters must be directly in a room", ident)
        visited = {ident}
        ancestor = parent
        while ancestor:
            need(ancestor["id"] not in visited, "Containment cycle", ident)
            visited.add(ancestor["id"])
            ancestor = source.get(ancestor.get("parent"))
        mapped[parent["id"]].add(mapped[ident])
        if e["kind"] == "container":
            need(e.get("state", "open") in ("open", "closed"), "Invalid container state", ident)
            mapped[ident].add_property(e.get("state", "open"))
    exits = set()
    for p in passages:
        ident = p["id"]
        need(ident not in source, "Duplicate passage ID", ident)
        need(p["from"] in source and source[p["from"]]["kind"] == "room" and
             p["to"] in source and source[p["to"]]["kind"] == "room" and p["from"] != p["to"], "Invalid passage endpoints", ident)
        direction = p["direction"]
        need(direction in OPPOSITE, "Invalid compass direction", ident)
        for exit_ in ((p["from"], direction), (p["to"], OPPOSITE[direction])):
            need(exit_ not in exits, "Compass exit is already occupied", ident)
            exits.add(exit_)
        path = maker.connect(getattr(mapped[p["from"]], direction), getattr(mapped[p["to"]], OPPOSITE[direction]))
        source[ident] = {"id": ident, "kind": "passage"}
        if p.get("door_name"):
            name = game_text(p["door_name"], ident, True)
            need(name.casefold() not in names, "Door names must be unique", ident)
            names.add(name.casefold())
            door = maker.new_door(path, name=name)
            mapped[ident] = door
            state = p.get("door_state", "open")
            need(state in ("open", "closed", "locked"), "Invalid door state", ident)
            door.add_property(state)
            key = p.get("key", "")
            need(state != "locked" or key, "Locked doors need a matching key", ident)
            if key:
                need(key in source and source[key]["kind"] == "key", "Door key reference is invalid", ident)
                maker.add_fact("match", mapped[key], door)
    for ident, (parent, _) in navigation.rooms.items():
        if parent:
            maker.add_fact("path_link", mapped[parent], mapped[ident])
            maker.add_fact("path_link", mapped[ident], mapped[parent])
            # TextWorld's room emitter only serializes compass relations. Emit
            # this extension's relations explicitly using generated engine IDs.
            options.kb.inform7_addons_code += (
                f"\nThe {mapped[parent].id} path-connects to the {mapped[ident].id}.\n"
                f"The {mapped[ident].id} path-connects to the {mapped[parent].id}.\n")
    maker.set_player(mapped[document["spawn"]])

    # Native Quests are attached to episode progression, not compiled endings.
    maker.validate()
    return maker, mapped


def raw_facts(state):
    # TextWorld 1.7's public facts replace IDs with human-readable names.
    # Require its tracked symbolic state; never fall back to prose/name matching.
    need(state.get("_facts") is not None, "TextWorld authoritative symbolic facts unavailable")
    return {(f.name, tuple((a.name, a.type) for a in f.arguments)) for f in state["_facts"]}


def environment_identity(document):
    content = {"semantics": SEMANTICS, "spawn": document["spawn"],
               "entities": document["entities"], "passages": document.get("passages", [])}
    if "navigation" in document:
        content["navigation"] = document["navigation"]
        content["navigation_semantics"] = "path-v1-adjacent"
    providers = {e.get("open_provider") for e in document["entities"]}
    if "application_catalog" in providers:
        content["observation_semantics"] = "native-open-resource-catalog-v1"
    elif "tool_catalog" in providers:
        content["observation_semantics"] = "native-open-catalog-v3"
    return identity(content)


class Session:
    def __init__(self, directory, *, tool_execution_mode: ToolExecutionMode = ToolExecutionMode.Production):
        self.directory = Path(directory)
        self.tool_execution_mode = ToolExecutionMode(tool_execution_mode)
        self.env = None
        self.game_file = None
        self.mapping = {}
        self.bindings = {}
        self.episode = None
        self.environment_id = ""
        self.build_id = 0
        self.navigation = None
        self.room_names = {}
        self.open_providers = {}
        self.authored_resources = set()
        self.catalog_descriptions = {}
        self.entity_names = {}
        self.tool_details_enabled = False
        self.known_catalog_tools = set()
        self.live_catalog_tools = set()
        self.provider_commands = {}
        self.working_directories = {}
        self.pending_host_action = None
        self.last_host_completion = None

    @property
    def done(self):
        return self.episode is not None and self.episode.result["status"] != "active"

    def close(self):
        if self.env:
            self.env.close()
        self.env = None
        self.pending_host_action = None
        self.last_host_completion = None

    @staticmethod
    def open_game(path):
        import textworld
        return textworld.start(str(path), request_infos=textworld.EnvInfos(
            won=True, lost=True, score=True, moves=True, location=True,
            inventory=True, description=True, facts=True, admissible_commands=True))

    def observation(self, state, engine_score=0, engine_done=False):
        facts = [{"predicate": name, "arguments": [self.mapping.get(symbol, symbol[0]) for symbol in args]}
                 for name, args in sorted(raw_facts(state))]
        room = next((f["arguments"][1] for f in facts
                     if f["predicate"] == "at" and f["arguments"][0] == "P"), "")
        episode = self.episode.result
        result = {"feedback": state.feedback, "description": state.get("description", ""),
                "inventory": state.get("inventory", ""), "location": state.get("location", ""),
                "room_id": room, "moves": state.get("moves", 0),
                "done": self.done, "won": episode["status"] == "succeeded", "lost": episode["status"] == "failed",
                "score": int(episode["status"] == "succeeded"), "episode": episode,
                "engine": {"done": bool(engine_done), "score": engine_score,
                           "won": bool(state.get("won")), "lost": bool(state.get("lost"))},
                "facts": facts, "admissible_commands": state.get("admissible_commands", [])}
        if state.get("_host_observation_request"):
            result["observation_request"] = state["_host_observation_request"]
        if self.provider_commands:
            commands = list(result["admissible_commands"])
            commands.append(self.provider_commands["inventory"])
            examine = self.provider_commands["examine/resource"]
            commands.extend(examine.format(target=tool) for tool in sorted(self.live_catalog_tools))
            result["admissible_commands"] = commands
        if self.tool_details_enabled:
            commands = list(result["admissible_commands"])
            for ident in self.catalogs_in_scope(state, "tool_catalog"):
                for tool_id in sorted(self.live_catalog_tools):
                    command = f"examine {tool_id} in {self.entity_names[ident]}"
                    if len(command) <= 512:
                        commands.append(command)
            result["admissible_commands"] = sorted(set(commands))
        if "application_catalog" in self.open_providers.values():
            result["open_resource_catalogs"] = {ident: self.entity_names[ident]
                for ident in self.catalogs_in_scope(state, "application_catalog")}
        if self.authored_resources:
            result["visible_authored_resources"] = sorted(self.authored_resources.intersection(
                self.observation_entity(state, action) for action in state["_game_progression"].valid_actions
                if action.name.startswith("examine/")))
        # Reopening an accessible open catalog refreshes its live listing.
        for ident in self.catalogs_in_scope(state):
            result["admissible_commands"].append("open " + self.entity_names[ident])
        result["admissible_commands"] = sorted(set(result["admissible_commands"]))
        if self.navigation and self.navigation.rooms:
            nav = self.navigation
            result["location_path"] = nav.paths[room]
            result["available_rooms"] = [{"id": ident, "path": nav.paths[ident], "name": self.room_names[ident]}
                                         for ident in nav.adjacent(room)]
            commands = [c for c in result["admissible_commands"] if not c.startswith("pathgo ")]
            # Advertise one short command per adjacent destination. Absolute
            # and relative go aliases remain valid for typed input/recordings.
            commands += [ENTER_CHILD.format(r=segment) for parent, segment in nav.rooms.values() if parent == room]
            if nav.rooms[room][0]:
                commands.append(GO_PARENT)
            result["admissible_commands"] = sorted(set(commands))
            result["feedback"] += "\nLOCATION: " + nav.paths[room]
        return result

    def observation_entity(self, state, action):
        if action is None or not (action.name.startswith("examine/") or action.name == "open/c"):
            return None
        kb = state["_game_progression"].game.kb
        matched = kb.rules[action.name].match(action)
        if not matched:
            return None
        target_name = {"examine/t": "t", "examine/d": "d", "open/c": "c"}.get(action.name, "o")
        target = next((v for p, v in matched.items() if p.name == target_name), None)
        return self.mapping.get((target.name, target.type)) if target else None

    def catalog_is_open(self, state, ident):
        symbol = self.bindings[ident]["symbol"]
        return ("open", (symbol,)) in raw_facts(state)

    def catalogs_in_scope(self, state, provider=None):
        # Use applicable native examine rules, including closed-container and
        # inventory visibility, rather than reimplementing world accessibility.
        result = set()
        for action in state["_game_progression"].valid_actions:
            ident = self.observation_entity(state, action)
            actual = self.open_providers.get(ident)
            if actual and (provider is None or actual == provider) and self.catalog_is_open(state, ident):
                result.add(ident)
        return sorted(result)

    def catalog_refresh(self, state, command):
        match = re.fullmatch(r"open\s+(?:the\s+)?(.+)", command.strip(), re.IGNORECASE)
        if match:
            target = " ".join(match.group(1).casefold().split())
            for ident in self.catalogs_in_scope(state):
                if target == " ".join(self.entity_names[ident].casefold().split()):
                    return ident
        return None

    def virtual_examine(self, state, command):
        if not self.tool_details_enabled:
            return None
        match = re.fullmatch(r"(?:examine|x)\s+(.+)", command.strip(), re.IGNORECASE)
        if not match:
            return None
        target = match.group(1).strip()
        catalogs = self.catalogs_in_scope(state, "tool_catalog")
        # Explicit catalog scope is unambiguous and remains replayable even if
        # a previously listed tool has since disappeared from the live registry.
        for ident in catalogs:
            suffix = " in " + self.entity_names[ident]
            if target.casefold().endswith(suffix.casefold()):
                tool_id = target[:-len(suffix)].strip()
                if tool_id:
                    return ident, self.canonical_tool_id(tool_id) or tool_id
        # Ordinary world names take precedence over the convenient bare form.
        # A collision can always be resolved through explicit catalog scope.
        normalized = " ".join(target.casefold().split())
        if any(" " + normalized + " " in " " + " ".join(name.casefold().split()) + " "
               for name in self.entity_names.values()):
            return None
        tool_id = self.canonical_tool_id(target)
        if tool_id is not None and len(catalogs) == 1:
            return catalogs[0], tool_id
        return None

    def virtual_resource_action(self, state, command):
        if "application_catalog" not in self.open_providers.values():
            return None
        for ident in self.catalogs_in_scope(state, "application_catalog"):
            name = self.entity_names[ident]
            if command.casefold() == NEXT_CATALOG.format(catalog=name).casefold():
                return ident, "next", ""
            match = re.fullmatch(r"(?:examine|x)\s+(.+)", command, re.IGNORECASE)
            suffix = " in " + name
            if match and match[1].casefold().endswith(suffix.casefold()):
                entry = match[1][:-len(suffix)].strip()
                if entry:
                    return ident, "inspect_entry", entry
        return None

    def is_host_tool_action(self, command, host_tools):
        verb = re.split(r"[ \t]+", command, maxsplit=1)[0]
        return verb in host_tools

    def canonical_tool_id(self, target):
        if target in self.known_catalog_tools:
            return target
        matches = [tool_id for tool_id in self.known_catalog_tools if tool_id.casefold() == target.casefold()]
        return matches[0] if len(matches) == 1 else None

    def step(self, env, command):
        """Shared dispatch for live play and deterministic witness replay."""
        previous_moves = env.state.get("moves", 0)
        resource_action = self.virtual_resource_action(env.state, command)
        virtual = self.virtual_examine(env.state, command)
        refresh = self.catalog_refresh(env.state, command)
        if resource_action:
            command = "examine " + self.entity_names[resource_action[0]]
        elif virtual:
            need(len(f"examine {virtual[1]} in {self.entity_names[virtual[0]]}") <= 512,
                 "Catalog inspection command exceeds 512 characters")
            command = "examine " + self.entity_names[virtual[0]]
        elif refresh:
            command = "examine " + self.entity_names[refresh]
        if self.navigation and self.navigation.rooms:
            state = env.state
            current = next(self.mapping[args[1]] for name, args in raw_facts(state)
                           if name == "at" and args[0][1] == "P")
            try:
                destination = self.navigation.resolve(current, command)
            except ValueError as error:
                raise WorldError(str(error)) from error
            need(not command.casefold().startswith("pathgo"), "Use enter, go <path>, or back")
            if destination:
                command = "pathgo " + self.room_names[destination]
        state, score, done = env.step(command)
        state.pop("_host_observation_request", None)
        state.pop("_world_command", None)
        action = state.get("_last_action")
        # TextWorld retains _last_action after failed commands; a new successful
        # action increments moves. Never disclose content based on a stale action.
        if (state.get("moves", 0) > previous_moves and action is not None
                and (action.name.startswith("examine/") or action.name == "open/c")):
            entity_id = self.observation_entity(state, action)
            provider = self.open_providers.get(entity_id)
            if provider:
                observation_request = {"provider": provider, "entity_id": entity_id}
                if provider == "application_catalog":
                    opened = self.catalog_is_open(state, entity_id)
                    if resource_action and entity_id == resource_action[0] and opened:
                        observation_request.update(action=resource_action[1], entry=resource_action[2])
                        name = self.entity_names[entity_id]
                        state["_world_command"] = (NEXT_CATALOG.format(catalog=name) if resource_action[1] == "next" else
                                                   f"examine {resource_action[2]} in {name}")
                    elif opened and (action.name == "open/c" or refresh == entity_id):
                        observation_request["action"] = "open"
                    else:
                        observation_request["action"] = "inspect_catalog"
                    state["_host_observation_request"] = observation_request
                elif virtual and entity_id == virtual[0] and self.catalog_is_open(state, entity_id):
                    observation_request.update(provider="tool_details", tool_id=virtual[1])
                    state["_world_command"] = f"examine {virtual[1]} in {self.entity_names[entity_id]}"
                    state["_host_observation_request"] = observation_request
                elif (action.name == "open/c" or refresh == entity_id) and self.catalog_is_open(state, entity_id):
                    state["_host_observation_request"] = observation_request
                elif action.name.startswith("examine/"):
                    # Virtual entries are not native contents: avoid the engine's
                    # automatic 'empty container' report when describing a catalog.
                    description = self.catalog_descriptions.get(entity_id) or "A catalog of currently available tools."
                    state["feedback"] = description + ("\nIt is open." if self.catalog_is_open(state, entity_id) else "\nIt is closed.")
        return state, score, done

    @staticmethod
    def command(value):
        need(isinstance(value, str) and 0 < len(value.strip()) <= 512 and not any(c in value for c in "\r\n\x00"),
             "Enter one command (512 characters max)")
        return value.strip()

    def provider_catalog_request(self, command):
        if command.casefold() == self.provider_commands["inventory"].casefold():
            return {"provider": "tool_catalog", "entity_id": "tool_catalog"}
        prefix, _, _ = self.provider_commands["examine/resource"].partition("{")
        if command.casefold().startswith(prefix.casefold()):
            tool = self.canonical_tool_id(command[len(prefix):].strip())
            if tool in self.live_catalog_tools:
                return {"provider": "tool_details", "entity_id": "tool_catalog", "tool_id": tool}
        return None

    def candidate_episode(self, game_file, bound, environment_id):
        candidate = self.open_game(game_file)
        try:
            state = candidate.reset()
            episode = Episode(bound, environment_id, raw_facts(state),
                              kb=state["_game_progression"].game.kb)
            return candidate, state, episode
        except BaseException:
            candidate.close()
            raise

    def handle(self, request):
        op = request["op"]
        mode = ToolExecutionMode(request.get("tool_execution_mode", self.tool_execution_mode))
        roster = request.get("catalog_tools", [])
        need(isinstance(roster, list) and all(isinstance(tool_id, str) and tool_id and
             not any(c in tool_id for c in "\r\n\x00") for tool_id in roster), "Invalid catalog tool roster")
        host_tools = request.get("host_action_tools", [])
        need(isinstance(host_tools, list) and all(isinstance(tool_id, str) and
             re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+", tool_id) for tool_id in host_tools),
             "Invalid host action tool roster")
        host_tools = set(host_tools)
        if op in ("compile", "validate"):
            provider_sandbox = request.get("provider_sandbox", False)
            need(type(provider_sandbox) is bool and (not provider_sandbox or mode == ToolExecutionMode.Sandbox),
                 "Provider-room worlds require Sandbox mode")
            document = (profile_world(self.directory / "profile")
                        if mode == ToolExecutionMode.Sandbox and not provider_sandbox else request["document"])
            open_providers = {e["id"]: e["open_provider"] for e in document.get("entities", [])
                                 if e.get("open_provider")}
            need(set(open_providers.values()).issubset(request.get("observation_providers", [])),
                 "Host observation support required; restart with the current client")
            navigation = PathNavigation(document)
            maker, mapping = build_world(document)
            next_build = self.build_id + 1
            path = self.directory / ("environment-%d.z8" % next_build)
            sources = {e["id"]: e for e in document["entities"]}
            sources.update({p["id"]: {"kind": "door"} for p in document.get("passages", []) if p.get("door_name")})
            bindings = {ident: {"kind": sources[ident]["kind"], "symbol": (entity.id, entity.type)}
                        for ident, entity in mapping.items()}
            # Goals travel separately; document-owned legacy endings are never applied.
            bound = BoundGoal(request.get("goal"), request.get("source_id", ""), bindings)
            game_file = maker.compile(str(path))
            env_id = environment_identity(document)
            candidate, state, episode = self.candidate_episode(game_file, bound, env_id)
            warnings = (["Achievability unknown until a successful replay; manual playtest only."]
                        if episode.result["achievability"] == "unknown" else [])
            if document.get("win_conditions") or document.get("fail_conditions"):
                warnings.append("Legacy world conditions ignored. Import them as a ConceptBlock Goal explicitly.")
            if op == "validate":
                candidate.close()
                return {"validated": True, "warnings": warnings, "episode": episode.result}
            self.close()
            self.env, self.game_file, self.bindings = candidate, game_file, bindings
            self.tool_execution_mode = mode
            self.mapping = {(entity.id, entity.type): ident for ident, entity in mapping.items()}
            self.environment_id, self.episode, self.build_id = env_id, episode, next_build
            self.navigation = navigation
            catalog = action_catalog()
            self.provider_commands = {item["id"]: item["command"] for item in catalog["live_commands"]} if provider_sandbox else {}
            self.working_directories = {
                entity["id"]: entity["initial_state"]["working_directory"]
                for entity in document["entities"]
                if provider_sandbox and "working_directory" in entity.get("initial_state", {})
            }
            self.open_providers = open_providers
            self.authored_resources = {e["id"] for e in document["entities"]
                                       if e.get("resource_binding") or e.get("open_provider") == "application_catalog"}
            self.catalog_descriptions = {e["id"]: e.get("description", "") for e in document["entities"] if e.get("open_provider")}
            self.entity_names = {e["id"]: e["name"] for e in document["entities"]}
            self.entity_names.update({p["id"]: p["door_name"] for p in document.get("passages", []) if p.get("door_name")})
            self.tool_details_enabled = "tool_details" in request.get("observation_providers", [])
            self.live_catalog_tools = set(roster)
            self.known_catalog_tools = set(roster)
            self.room_names = {e["id"]: e["name"] for e in document["entities"] if e["kind"] == "room"}
            return {"state": self.observation(state), "warnings": warnings,
                    "action_catalog": catalog, "build_id": self.build_id, "environment_id": env_id}
        need(self.env is not None and mode == self.tool_execution_mode,
             "Compile an environment for the selected execution mode first")
        self.live_catalog_tools = set(roster)
        self.known_catalog_tools.update(roster)
        if op in ("start_episode", "reset"):
            bound = (BoundGoal(request.get("goal"), request.get("source_id", ""), self.bindings)
                     if op == "start_episode" else self.episode.bound)
            candidate, state, episode = self.candidate_episode(self.game_file, bound, self.environment_id)
            self.close()
            self.env, self.episode = candidate, episode
            return {"state": self.observation(state), "build_id": self.build_id, "environment_id": self.environment_id}
        if op == "complete_host_action":
            action_id = request.get("action_id")
            effects = request.get("effects")
            need(mode == ToolExecutionMode.Sandbox and type(action_id) is int and action_id > 0,
                 "A Sandbox host action ID is required")
            if self.last_host_completion != (action_id, effects):
                need(not self.done and action_id == self.pending_host_action,
                     "Effects must belong to the pending Sandbox host action")
                self.episode.record_provider_effects(raw_facts(self.env.state), effects)
                self.pending_host_action = None
                self.last_host_completion = (action_id, effects)
            result = self.observation(self.env.state)
            result.pop("observation_request", None)
            return {"state": result}
        if op == "step":
            need(not self.done, "Episode is finished; reset or start another Goal")
            command = self.command(request.get("command", ""))
            self.pending_host_action = None
            self.last_host_completion = None
            if self.is_host_tool_action(command, host_tools):
                if mode == ToolExecutionMode.Sandbox:
                    self.pending_host_action = request.get("id")
                result = self.observation(self.env.state)
                result.pop("observation_request", None)
                # Echo the host's exact input before native trimming changes a resource name.
                result["host_action_request"] = {"command": request["command"]}
                return {"state": result}
            if self.provider_commands:
                request = self.provider_catalog_request(command)
                if request:
                    result = self.observation(self.env.state)
                    result["observation_request"] = request
                    return {"state": result}
            previous_moves = self.env.state.get("moves", 0)
            state, score, engine_done = self.step(self.env, command)
            self.episode.advance(raw_facts(state), engine_done, command)
            result = self.observation(state, score, engine_done)
            last = state.get("_last_action")
            if state.get("moves", 0) > previous_moves and last and last.name.startswith("examine/"):
                resource = self.working_directories.get(self.observation_entity(state, last))
                if resource:
                    result["resource_inspection"] = resource
            return {"state": result}
        if op == "verify_solution":
            commands = request.get("commands", [])
            need(isinstance(commands, list) and len(commands) <= 1000, "A solution supports 0-1000 commands")
            commands = [self.command(command) for command in commands]
            need(not any(self.is_host_tool_action(command, host_tools) for command in commands),
                 "Host actions cannot be replayed as native solution witnesses")
            witness = request.get("witness")
            if witness is not None:
                need(isinstance(witness, dict) and witness.get("identity") == self.episode.identity,
                     "Saved solution is stale for the environment, starting state, Goal, or evaluator")
            replay, state, episode = self.candidate_episode(self.game_file, self.episode.bound, self.environment_id)
            try:
                canonical_commands = []
                need(episode.identity == self.episode.identity, "Replay starting state differs from the active episode")
                for command in commands:
                    need(episode.result["status"] == "active", "Solution contains commands after the episode ended")
                    state, _, done = self.step(replay, command)
                    canonical_commands.append(state.get("_world_command", command))
                    episode.advance(raw_facts(state), done, command)
                need(episode.result["status"] == "succeeded", "Recorded commands do not verify Goal success")
                self.episode.witness_verified = True
                self.episode.result["achievability"] = "achievable"
                return {"verified": True, "commands": canonical_commands, "achievability": "achievable",
                        "witness": {"identity": episode.identity, "commands": canonical_commands}}
            finally:
                replay.close()
        raise WorldError("Unknown operation: " + str(op))

def serve(directory):
    directory = Path(directory)
    session = Session(directory)
    last_request = time.monotonic()
    try:
        while not (directory / "stop").exists():
            request_path = directory / "request.json"
            if not request_path.exists():
                if time.monotonic() - last_request > 900:
                    return
                time.sleep(0.03)
                continue
            request_id = None
            try:
                need(request_path.stat().st_size <= MAX_BYTES, "Request exceeds 16 MB")
                request = json.loads(request_path.read_text(encoding="utf-8"))
                request_id = request["id"]
                need(request.get("protocol") == 2, "Unsupported worker protocol; restart/recompile with the current client")
                response = {"protocol": 2, "id": request_id, "ok": True, "result": session.handle(request)}
            except Exception as error:
                traceback.print_exc()
                response = {"protocol": 2, "id": request_id, "ok": False,
                            "error": str(error), "entity_id": getattr(error, "entity_id", ""),
                            "source_id": getattr(error, "source_id", ""),
                            "collection": getattr(error, "collection", ""), "index": getattr(error, "index", -1)}
            request_path.unlink(missing_ok=True)
            temporary = directory / "response.tmp"
            temporary.write_text(json.dumps(response, ensure_ascii=True), encoding="utf-8")
            temporary.replace(directory / "response.json")
            last_request = time.monotonic()
    finally:
        session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    serve(parser.parse_args().session)

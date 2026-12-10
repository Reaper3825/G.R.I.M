"""The shared registry of facts that can satisfy a Goal requirement."""
from dataclasses import dataclass


PORTABLE = frozenset({"object", "key", "food"})
OPENABLE = frozenset({"container", "door"})
FILE_WRITTEN = "file_written"


@dataclass(frozen=True)
class WorldCondition:
    fact: str
    subject_kinds: frozenset
    target_kind: str = ""
    implicit: str = ""

    def bind(self, subject, target, entities, player, inventory):
        entity = entities.get(subject)
        if entity is None:
            raise ValueError("Evidence references a missing entity or door")
        symbol = tuple(entity["symbol"])
        if self.target_kind:
            holder = entities.get(target)
            if entity["kind"] not in self.subject_kinds or holder is None or holder["kind"] != self.target_kind:
                raise ValueError("Invalid subject/target types for " + self.fact)
            return self.fact, (symbol, tuple(holder["symbol"]))
        if target:
            raise ValueError("Unary evidence must not have a target")
        if entity["kind"] not in self.subject_kinds:
            raise ValueError("Invalid subject type for " + (self.implicit or self.fact))
        if self.implicit == "player_at":
            return self.fact, (tuple(player), symbol)
        if self.implicit == "carrying":
            return self.fact, (symbol, tuple(inventory))
        return self.fact, (symbol,)


class FileWrittenCondition:
    def bind(self, subject, target, entities, player, inventory):
        if target:
            raise ValueError("Unary evidence must not have a target")
        return self.fact(subject)

    def fact(self, path):
        if (not isinstance(path, str) or not 3 <= len(path) <= 1024 or
                path[0] not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" or path[1] != "/" or
                any(ch in '\\:<>"|?*' or ord(ch) < 32 for ch in path)):
            raise ValueError("Expected a drive-relative Sandbox file path")
        if any(not part or len(part) > 255 or part.endswith((".", " ")) for part in path[2:].split("/")):
            raise ValueError("Expected ordinary Sandbox path components")
        return FILE_WRITTEN, (("sandbox-file:" + path, "sandbox_file"),)

    def from_effect(self, effect):
        if set(effect) != {"type", "path", "revision"}:
            raise ValueError("file_written requires a path and revision")
        revision = effect["revision"]
        if (not isinstance(revision, str) or not 1 <= len(revision) <= 128 or
                any(ord(ch) < 32 for ch in revision)):
            raise ValueError("Invalid file write revision")
        return self.fact(effect["path"])


CONDITIONS = {
    "player_at": WorldCondition("at", frozenset({"room"}), implicit="player_at"),
    "carrying": WorldCondition("in", PORTABLE, implicit="carrying"),
    "eaten": WorldCondition("eaten", frozenset({"food"})),
    "open": WorldCondition("open", OPENABLE),
    "closed": WorldCondition("closed", OPENABLE),
    "locked": WorldCondition("locked", OPENABLE),
    "at": WorldCondition("at", PORTABLE, target_kind="room"),
    "in": WorldCondition("in", PORTABLE, target_kind="container"),
    "on": WorldCondition("on", PORTABLE, target_kind="supporter"),
    FILE_WRITTEN: FileWrittenCondition(),
}


def provider_facts(effects):
    if not isinstance(effects, list) or not 1 <= len(effects) <= 64:
        raise ValueError("Expected one to 64 provider effects")
    facts = set()
    for effect in effects:
        if not isinstance(effect, dict) or not isinstance(effect.get("type"), str):
            raise ValueError("Expected a typed provider effect")
        condition = CONDITIONS.get(effect["type"])
        decode = getattr(condition, "from_effect", None)
        if decode is None:
            raise ValueError("Unsupported provider effect: " + effect["type"])
        facts.add(decode(effect))
    return facts

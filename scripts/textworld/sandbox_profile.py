"""Project a copied PC drive tree into a native TextWorld path world."""
import hashlib
import json
import re


def profile_world(profile):
    drives = profile / "drives"
    if not drives.is_dir():
        raise ValueError("Sandbox session has no profile drives")

    index = json.loads((profile / "file_list.json").read_text(encoding="utf-8-sig"))
    descriptions = {
        entry["path"].replace("\\", "/").casefold(): entry.get("description", "")
        for entry in index
    }
    entities = [
        {"id": "profile", "kind": "room", "name": "Sandbox PC",
         "description": "Choose a drive to explore this PC profile."}
    ]
    rooms = [{"id": "profile", "parent": "", "segment": ""}]
    directory_ids = {drives: "profile"}
    names = {"sandbox pc"}
    segments = set()

    for entry in sorted(drives.rglob("*")):
        relative = entry.relative_to(drives)
        folder = entry.is_dir()
        digest = hashlib.sha256(relative.as_posix().encode("utf-8")).hexdigest()[:16]
        ident = ("directory-" if folder else "file-") + digest
        parent = directory_ids[entry.parent]
        name = re.sub(r"[^A-Za-z0-9 -]+", " ", entry.name).strip() or "Entry"
        if not name[0].isalpha():
            name = "Entry " + name
        name = name[:80].rstrip()
        if name.casefold() in names:
            name = (name[:63].rstrip() + " " + digest)
        names.add(name.casefold())
        profile_path = relative.parts[0] + ":/" + "/".join(relative.parts[1:])
        description = "Path: " + profile_path
        metadata = descriptions.get(profile_path.casefold(), "")
        if metadata:
            description += ". " + metadata
        description = " ".join(re.sub(r'["\[\]\\\x00]', " ", description).split())
        entity = {"id": ident, "kind": "room" if folder else "object",
                  "name": name, "description": description}
        if folder:
            segment = re.sub(r"[^A-Za-z0-9_-]+", "-", entry.name).strip("-")[:80] or "directory"
            if (parent, segment.casefold()) in segments:
                segment = segment[:63] + "-" + digest
            segments.add((parent, segment.casefold()))
            directory_ids[entry] = ident
            rooms.append({"id": ident, "parent": parent, "segment": segment})
        else:
            entity["parent"] = parent
        entities.append(entity)

    return {"format": "grim-world", "version": 4, "spawn": "profile",
            "entities": entities, "passages": [],
            "navigation": {"mode": "path", "rooms": rooms}}

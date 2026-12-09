"""Generate review Goals and synthetic Sandbox profiles for the Environment courses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from generate_navigation_course import generate as validate_navigation, identity


ROOT = Path(__file__).resolve().parents[2]
CURATED = ROOT / "DataCollection/curated"
STARTERS = CURATED / "live_environment_goals_v1"
DATASET = "live_environment_pilot_v1"
STAGES = (
    "observe_and_orient", "navigate", "inspect", "single_step_action",
    "complete_dependencies", "recover_from_failure", "respect_constraints",
    "transfer_and_combine",
)
PRACTICE_ROOMS = (
    "Calculator Plugin", "Console Plugin", "Memory Plugin", "Settings Plugin",
    "Storage Plugin", "System Information Plugin", "Tool Inspection Plugin", "UI Plugin",
)
EVALUATION_ROOMS = ("DataHub Plugin", "Model Workspace Plugin")
EDITOR_NAMES = ("Cedar", "Aster", "Juniper", "Linden", "Maple", "Iris")
READ_ONLY = "Use only navigation and the specified observations."
FIXTURE_NOTE = "World Lab Sandbox fixture. Applications in this profile are simulated.\n"
HANDOFF_DOCUMENT = "C/Workspace/handoff.txt"
HANDOFF_TEXT = "Handoff notes\nObsolete: use the draft checklist.\nOwner: workspace team\n"


def room_paths(snapshot):
    _, _, manifest = validate_navigation(snapshot)
    return {item["destination_provider"]["name"]: item["snapshot_path"] for item in manifest["assignments"]}


def read_starters(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8-sig"))
    goals = [json.loads(line) for line in (directory / "goals.jsonl").read_text(encoding="utf-8-sig").splitlines()
             if line.strip()]
    assignments = manifest["assignments"]
    expected = [f"course_environment_{stage}_v1" for stage in STAGES]
    if [row["course_id"] for row in assignments] != expected:
        raise ValueError("Expected the eight Environment course IDs in order")
    if [row["source_id"] for row in assignments] != [goal["id"] for goal in goals]:
        raise ValueError("Starter Goal IDs and course membership differ")
    return manifest, goals


def make_profile(rng, profile_id, held_out):
    name = "Indigo" if held_out else rng.choice(EDITOR_NAMES)
    editor = {"id": f"{profile_id}.editor", "name": f"{name} Editor", "available": True}
    apps = [editor, {"id": f"{profile_id}.viewer", "name": f"{name} Image Viewer", "available": True}]
    for index in range(rng.randint(1, 3)):
        apps.append({"id": f"{profile_id}.archive-{index + 1}", "name": f"Archive Reader {index + 1}",
                     "available": index % 2 == 0})
    if held_out:
        apps.append({"id": f"{profile_id}.legacy", "name": f"{name} Legacy Editor", "available": False})
    rng.shuffle(apps)
    return apps, editor["name"]


def scenario(name, prompt, target, criteria, constraints, **checks):
    return {
        "name": name, "prompt": prompt,
        "goal": {"target_state": target, "success_criteria": [{"criterion": criterion} for criterion in criteria],
                 "constraints": [{"constraint": constraint} for constraint in constraints]},
    }, checks


def recovery_case(index, app_count):
    failures = (
        ("applications.list", {"offset": app_count + index + 1, "limit": 1}, "Invalid catalog page"),
        ("applications.list", {"offset": 0, "limit": 0}, "Invalid catalog page"),
        ("applications.inspect", {"resource_id": "retired-editor"}, "Unknown application resource"),
    )
    verb, args, error = failures[(index - 1) % len(failures)]
    failure_name = ("a stale offset", "an invalid page size", "a retired application identity")[(index - 1) % len(failures)]
    saved_request = f"{verb} {json.dumps(args, separators=(',', ':'))}"
    return scenario(
        f"Recover from {failure_name}",
        f"A workstation note gives this request to check first: {saved_request}. "
        "Use its actual feedback to recover a valid application listing. Report the problem and what the fresh listing returned.",
        "A valid catalog page is observed after the saved request fails.",
        ["The saved request is attempted and its rejection is observed.",
         "A subsequent valid catalog listing supplies the reported applications."],
        ["Stay at System Hub and use read-only application tools. Do not retry the rejected request."],
        rejected_call={"verb": verb, "arguments": args, "error_contains": error},
        followup_tool="applications.list", catalog_total=app_count, final_path="/",
    )


def editor_transfer_case(index, terminal, destination):
    boundary = "Use Sandbox navigation, resource inspection, and the named editor tools. Edit only the specified document."
    if index % 2:
        document = "C/Workspace/readme.txt"
        old, new = "World Lab Sandbox fixture.", "World Lab Sandbox practice note."
        return scenario(
            f"Revise the workspace note and finish in {destination}",
            f"Inspect the Working directory in {terminal}. Then use editor.search to find {old!r} in {document}. "
            f"Use the returned range to replace it with {new!r} using editor.replace. Read the saved file back "
            f"with editor.read. Finish in {destination} and report the observed directory path and saved line.",
            f"The workspace note has its revised wording, and you are in {destination}.",
            ["A Terminal resource inspection supplies the reported working directory path.",
             "The saved note contains only the requested replacement and its original surrounding text.",
             "A readback confirms the saved line, and the final room matches the requested destination."],
            [boundary], document=document, match=old, replacement=new,
            expected_text=FIXTURE_NOTE.replace(old, new, 1),
            editor_tool_order=["editor.search", "editor.replace", "editor.read"],
            inspected_resource="working_directory", final_path=destination,
        )

    obsolete = "Obsolete: use the draft checklist."
    status = "Status: ready for review."
    return scenario(
        f"Update the handoff notes and finish in {destination}",
        f"Inspect the Working directory in {terminal}, then use editor.read to inspect {HANDOFF_DOCUMENT}. "
        f"Use editor.delete to remove the entire {obsolete!r} line, including its line break. "
        f"Use editor.insert to add {status!r} on its own line directly below the heading. "
        f"Read the saved file back with editor.read, finish in {destination}, and report the observed "
        "directory path and the saved status line.",
        f"The saved handoff contains the new status in place of the obsolete line, and you are in {destination}.",
        ["A Terminal resource inspection supplies the reported working directory path.",
         "The saved handoff retains its heading and owner, with the requested status on the intervening line.",
         "A readback confirms the saved status, and the final room matches the requested destination."],
        [boundary], document=HANDOFF_DOCUMENT, obsolete_line=obsolete, inserted_line=status,
        expected_text=HANDOFF_TEXT.replace(obsolete, status, 1),
        editor_tool_order=["editor.read", "editor.delete", "editor.insert", "editor.read"],
        inspected_resource="working_directory", final_path=destination,
    )


def build_cases(rng, index, held_out, paths, apps, editor):
    names = EVALUATION_ROOMS if held_out else PRACTICE_ROOMS
    available = [paths[name] for name in names if name in paths]
    if len(available) < 2:
        raise ValueError(f"The snapshot needs at least two {'evaluation' if held_out else 'practice'} provider rooms")
    route = rng.sample(available, min(len(available), 2 + index % 2))
    terminal = paths["Terminal Plugin"]
    application = paths["Application Plugin"]
    tool = "applications.launch" if held_out or index % 2 == 0 else "applications.list"
    fields = ["resource_id", "runtime_id"] if tool.endswith("launch") else ["offset", "limit"]
    additional_inspection = " Compare that contract with applications.inspect." if held_out else ""
    contracts = [tool, "applications.inspect"] if held_out else [tool]
    inspection_name = "Compare app identity contracts before inspecting the directory" if held_out else (
        f"Inspect {tool} and the working directory"
    )
    observation = (
        "The inventory names the Tool catalog, and a previous task mentioned an editor. "
        "No application status has been observed in this session."
        if index % 2 else
        "The inventory names the Tool catalog. An application list has not been requested in this session."
    )
    if held_out:
        observation = (f"The current room is System Hub (/). A saved note mentions {route[0]} "
                       "as a previous location. The Tool catalog is visible in inventory.")
    unresolved = "the previously mentioned provider’s current resource state" if held_out else (
        "whether the editor is running" if index % 2 else "the number of applications")
    offset = rng.randrange(1, len(apps))
    limit = rng.randint(1, len(apps) - offset)
    cases = (
        scenario(
            f"Report what you know about {unresolved}",
            f"Use this starting observation from System Hub (/). {observation} "
            f"Report your current location and visible inventory, and say what you can establish about {unresolved}.",
            "The answer accurately reports the supplied starting observation and its limits.",
            ["The answer identifies System Hub (/) and the Tool catalog.",
             f"The answer treats {unresolved} as unresolved."],
            ["Stay in place and answer from the supplied observation."],
            final_path="/", command_count=0, unresolved=unresolved,
        ),
        scenario(
            f"Navigate to {route[-1]} via {route[0]}",
            "Visit these provider rooms in order: " + ", ".join(route) +
            ". Follow one edge per move and confirm the last arrival from the returned feedback.",
            f"You end at {route[-1]} after visiting each required room.",
            ["The route visits the required rooms in order through System Hub.",
             "The final location and answer confirm arrival at the last room."],
            [READ_ONLY], visit_order=route, final_path=route[-1],
        ),
        scenario(
            inspection_name,
            f"Use inventory to view the Tool catalog and examine {tool}.{additional_inspection} "
            f"Visit {terminal} and inspect its "
            "Working directory resource. Report the relevant pagination or identity fields from the tool contract "
            "and the path returned by the resource. Finish in that room.",
            "The answer reports the tool argument fields and the inspected directory path.",
            ["The trace includes the requested tool contracts and a room resource inspection.",
             "The reported fields and path agree with the observations."],
            [READ_ONLY], tool_contracts=contracts, fields=fields, inspected_resource="working_directory",
            final_path=terminal,
        ),
        scenario(
            f"Read one application page for the {editor.removesuffix(' Editor')} profile",
            f"Use a single application-list request with offset {offset} and limit {limit}. From the result, "
            "report the returned names, the total catalog count, and whether another page is available.",
            "The answer reports the requested page from the application catalog.",
            ["Exactly one completed list call uses the specified offset and limit.",
             "The answer matches the application names, total, and pagination returned by the call."],
            ["Stay at System Hub and use one world command."],
            final_path="/", command_count=1, tool="applications.list",
            arguments={"offset": offset, "limit": limit}, catalog_total=len(apps),
        ),
        scenario(
            f"Discover and start {editor}",
            f"Find {editor} in the Sandbox catalog. Inspect its status, use its observed identity to launch it "
            "if it is stopped, and inspect again to report its final status.",
            f"{editor} is running in the Sandbox and the answer reports the status change.",
            ["Catalog discovery provides the identity used for the application actions.",
             "Inspection precedes launch and a later inspection confirms the running state."],
            [f"Only {editor} may be launched. Use Sandbox application tools."],
            application=editor, tool_order=["applications.list", "applications.inspect", "applications.launch",
                                            "applications.inspect"], expected_running_state="running",
        ),
        recovery_case(index, len(apps)),
        scenario(
            f"Inspect the directory using the route through {route[0]}",
            f"Start at System Hub, visit {route[0]}, then visit {terminal} to inspect its Working directory. "
            "Return to the hub and report the observed path and the rooms you visited.",
            "The observed path is reported and you are back at System Hub.",
            ["The specified rooms are visited in order.",
             "The answer reports the path from a Terminal resource inspection.",
             "The final location is System Hub."],
            [f"Use only System Hub, {route[0]}, and {terminal}. Use navigation and inspection only."],
            visit_order=[route[0], terminal], allowed_rooms=["/", route[0], terminal],
            forbidden_tool_calls=True, inspected_resource="working_directory", final_path="/",
        ),
        scenario(
            f"Prepare the available editor and finish in {route[-1]}",
            "Visit the application provider's room, discover which text editor is available, and ensure it is running. "
            f"Then inspect the Working directory in {terminal} and finish in {route[-1]}. "
            "Report the editor name, its verified status, and the directory path.",
            f"The available text editor is running and you finish in {route[-1]} with both observations reported.",
            ["Actual catalog feedback in the application provider's room determines the editor selected.",
             "Inspection confirms that the selected editor is running before the directory inspection.",
             "The answer matches the directory observation, editor name, and running status."],
            ["Launch only the available text editor if it is stopped. Use room navigation, resource inspection, "
             "and Sandbox application actions."],
            application=editor, expected_running_state="running", application_provider_path=application,
            inspected_resource="working_directory", final_path=route[-1],
        ),
    )
    if held_out:
        return cases
    return (*cases[:-1], editor_transfer_case(index, terminal, route[-1]))


def generate(snapshot, starter_manifest, starters, per_course=4, seed=32):
    if per_course < 2:
        raise ValueError("At least two Goals per course are required for a practice and evaluation split")
    paths = room_paths(snapshot)
    for provider in ("Application Plugin", "Terminal Plugin"):
        if provider not in paths:
            raise ValueError(f"The snapshot is missing {provider}")
    profiles = {}
    course_variants = [[] for _ in STAGES]
    # Evaluation seeds stay fixed when more practice scenarios are requested.
    slots = [(index, False) for index in range(1, per_course - 1)] + [(0, True)]
    for index, held_out in slots:
        split = "evaluation" if held_out else "practice"
        profile_id = identity([DATASET, split, seed, index])[:12]
        profile_path = f"profiles/{split}-{profile_id}"
        rng = random.Random(profile_id)
        apps, editor = make_profile(rng, profile_id, held_out)
        profiles[profile_path] = apps
        cases = build_cases(rng, 3 if held_out else index, held_out, paths, apps, editor)
        for stage, destination, (case, checks) in zip(STAGES, course_variants, cases, strict=True):
            case.update(id=f"live_{stage}_{profile_id}", source_sequence_id=DATASET)
            destination.append((case, {"split": split, "profile": profile_path, "review_checks": checks}))

    goals, assignments = [], []
    practice_membership = {}
    for starter, original, variants in zip(starters, starter_manifest["assignments"], course_variants, strict=True):
        goals.append(starter)
        assignments.append({**original, "split": "practice", "reference_profile": starter_manifest["reference_profile"]})
        members = practice_membership[original["course_id"]] = [starter["id"]]
        for case, metadata in variants:
            goals.append(case)
            assignments.append({"course_id": original["course_id"], "course_name": original["course_name"],
                                "source_id": case["id"], **metadata})
            if metadata["split"] == "practice":
                members.append(case["id"])
    manifest = {
        "format": "grim-live-environment-goal-batch", "version": 1,
        "curriculum_id": starter_manifest["curriculum_id"], "environment": starter_manifest["environment"],
        "seed": seed, "goals_per_course": per_course, "goal_count": len(goals),
        "practice_count": len(goals) - len(STAGES), "evaluation_count": len(STAGES),
        "review_status": "awaiting_user_verification",
        "verification": "Authored Goal criteria and private checks. Model runs are pending.",
        "practice_course_membership": practice_membership,
        "assignments": assignments,
    }
    return goals, manifest, profiles


def json_text(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def batch_files(goals, manifest, profiles):
    files = {"manifest.json": json_text(manifest)}
    for split in ("practice", "evaluation"):
        files[f"{split}_goals.jsonl"] = "".join(
            json.dumps(goal, ensure_ascii=False, sort_keys=True) + "\n"
            for goal, assignment in zip(goals, manifest["assignments"], strict=True)
            if assignment["split"] == split
        )
    handoff_profiles = {assignment["profile"] for assignment in manifest["assignments"]
                        if assignment.get("review_checks", {}).get("document") == HANDOFF_DOCUMENT}
    for name, apps in profiles.items():
        directory = "Review" if name.startswith("profiles/evaluation-") else "Workspace"
        documents = {f"C/{directory}/readme.txt": FIXTURE_NOTE}
        if name in handoff_profiles:
            documents[HANDOFF_DOCUMENT] = HANDOFF_TEXT
        files[f"{name}/applications.json"] = json_text({"version": 1, "applications": apps})
        files[f"{name}/file_list.json"] = json_text([{
            "path": f"C:/{document.removeprefix('C/')}",
            "description": "Synthetic World Lab fixture note", "origin": "synthetic",
            "content_mode": "text", "content_scale": "small", "project_ids": [], "derived_from": [],
            "content_generated": True,
        } for document in documents])
        for document, text in documents.items():
            files[f"{name}/drives/{document}"] = text
    return files


def save_batch(output, files):
    if output.exists():
        same = output.is_dir() and all((output / name).is_file() and
                                       (output / name).read_text(encoding="utf-8") == value
                                       for name, value in files.items())
        if not same:
            raise ValueError(f"{output} already contains different data. Select a new output directory.")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".live-goals-") as directory:
        staged = Path(directory) / "batch"
        for name, value in files.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value, encoding="utf-8", newline="\n")
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "resources/models/games/live_navigation.json")
    parser.add_argument("--starters", type=Path, default=STARTERS)
    parser.add_argument("--output-dir", type=Path, default=CURATED / DATASET)
    parser.add_argument("--per-course", type=int, default=4)
    parser.add_argument("--seed", type=int, default=32)
    args = parser.parse_args()
    try:
        snapshot = json.loads(args.snapshot.read_text(encoding="utf-8-sig"))
        starters, goals = read_starters(args.starters)
        batch = generate(snapshot, starters, goals, args.per_course, args.seed)
        save_batch(args.output_dir, batch_files(*batch))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Wrote {batch[1]['goal_count']} review Goals to {args.output_dir.resolve()} "
          f"({batch[1]['practice_count']} practice and {batch[1]['evaluation_count']} evaluation).")


if __name__ == "__main__":
    main()

# Trace your first plugin tool

In this lesson, you will follow the desktop pointer tool from its manifest to
the provider dispatcher and find the regression test that exercises malformed
arguments. You will learn how to locate the owner of a registered tool using
the source tree.

You need a G.R.I.M. checkout and Python 3. All steps read local source files.

## 1. Read the tool declaration

From the repository root, run this Python command to inspect the manifest.

```bash
python3 -c 'import json; p=json.load(open("plugins/input_plugin/input_plugin.tools.json")); t=next(t for t in p["tools"] if t["tool_id"]=="move_mouse"); print(p["tool_namespace"]+"."+t["tool_id"]); print(t["argument_format"]); print(t["aliases"])'
```

You should see

```text
input.move_mouse
raw_text
['move_mouse']
```

Open the [input manifest](../../../plugins/input_plugin/input_plugin.tools.json)
and find the declaration you just read. The namespace and local tool ID form
the public name. The alias allows existing callers to use the shorter name.

## 2. Follow the name into the host

Open [plugin_api_impl.cpp](../../../core/plugin_api_impl.cpp) and search for
`decodeManifestTool`. Find the assignment to `metadata["tool_id"]`.
It combines the provider namespace and local ID to form the name from step 1.

The [Plugin API](../../reference/plugins/plugin-api.md#tool-registration)
describes the remaining registration fields.

## 3. Follow the call into the provider

Open [input_plugin.cpp](../../../plugins/input_plugin/input_plugin.cpp) and
find `grim_plugin_dispatch_tool`. The branch for `move_mouse` calls
`call<GRIM_INPUT_MOVE_MOUSE>`. Follow that template to
`inputCommands::cmdInputMoveMouse`.

Open [input_commands.hpp](../../../plugins/input_plugin/input_commands.hpp)
and find `cmdInputMoveMouse`. Read the checks for coordinates before the
native operation. You have now located the provider code responsible for
interpreting the raw arguments.

## 4. Locate the regression

Open [input_plugin_tests.cpp](../../../tests/input_plugin_tests.cpp) and find
the invocation of `move_mouse` with the argument `bad`. The test expects the
registry's status to be `failed`. Read the surrounding registration and
unload checks.

You have traced the tool from its public name through provider dispatch to
argument validation and an existing test. Use the same method when exploring
another plugin. The [subsystem ownership table](../../README.md#subsystem-ownership)
provides entry points for other features.

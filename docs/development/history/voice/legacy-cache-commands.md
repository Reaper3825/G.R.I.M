# TTS Cache Management

**Historical reference.** This describes the host voice implementation before
the voice provider migration. See the [current voice provider](../../../../plugins/voice_plugin/README.md)
for explicit configuration, capture, synthesis, and cache tools.

Source-verified November 8, 2026.

## Current source and commands

[voice_plugin::grim_plugin_init](https://github.com/Reaper3825/G.R.I.M/blob/cf10ccddc656370dbfccab296a3e0e514a2edf89/plugins/voice_plugin/voice_plugin.cpp#L19)
registers `clear_tts_cache` and `reset_tts_cache`. Both are raw-text tools with
no declared parameters or aliases; their handlers ignore supplied arguments.
They request confirmation.
`clear_cache` / `reset_cache` are not the registered tool names.

| Tool | Implemented behavior |
|---|---|
| `clear_tts_cache` | Shut down cache, delete its index, remove immediate `.wav` entries in configured temp/cache directories, reinitialize cache. |
| `reset_tts_cache` | Perform the same wipe, then call host precaching. |

The [handlers](https://github.com/Reaper3825/G.R.I.M/blob/cf10ccddc656370dbfccab296a3e0e514a2edf89/plugins/voice_plugin/cache_commands.cpp#L12) implement filesystem
work in the plugin. The [host voice service](https://github.com/Reaper3825/G.R.I.M/blob/cf10ccddc656370dbfccab296a3e0e514a2edf89/core/plugin_api.hpp#L404), added
in API v3.7, owns cache lifecycle, synthesis, and precaching; this is not a core
plugin registration.

Paths come from `hostVoice::paths()` (`temp`, `cache`, `cache_index`), not a
hardcoded drive. This is not a recursive deletion of every file or directory.
Failures return `ERR_CACHE_CLEAR_FAILED` / `ERR_CACHE_RESET_FAILED`; a failed
operation is not transactional and can leave a partial wipe.

## Precaching limits

[Voice::preCacheCommonPhrases](https://github.com/Reaper3825/G.R.I.M/blob/cf10ccddc656370dbfccab296a3e0e514a2edf89/voice/voice_speak.cpp#L694) attempts 17 phrases
through `synthesize`, including `Yes` but **not** `Yes?`. Failed synthesis does
not make the reset handler's completion acknowledgment proof that all audio was
regenerated. There is no verified regeneration-time guarantee.

The selected provider is CosyVoice
([initTTS](https://github.com/Reaper3825/G.R.I.M/blob/cf10ccddc656370dbfccab296a3e0e514a2edf89/voice/voice_speak.cpp#L531)); XTTS is retained legacy source.
Cache clearing does not repair a duplicated phrase in reference audio.

## Historical context

The original report attributed a repeated "Yes?" to audio data rather than
duplicate command execution. That recording diagnosis was not re-measured here.
Obsolete registration instructions and XTTS timing estimates have been removed.

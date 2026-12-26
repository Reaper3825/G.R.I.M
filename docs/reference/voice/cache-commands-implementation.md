# Voice cache and precaching

The [voice provider](../../../plugins/voice_plugin/README.md) owns the cached
audio and its lifecycle. It initializes the cache when the selected TTS
provider starts.

| Tool | Arguments | Behavior |
|---|---|---|
| `voice.cache.status` | `{}` | Returns cache statistics from the configured runtime. |
| `voice.precache` | `{}` | Requires started TTS. Stops the speech queue, generates the common phrases synchronously, then restarts the queue. |
| `voice.stop` | `{}` | Stops active workers, playback, and models while retaining configuration. |

The [manifest](../../../plugins/voice_plugin/voice_plugin.tools.json) defines
the public tool IDs. The [dispatcher](../../../plugins/voice_plugin/voice_plugin.cpp)
validates configuration and TTS startup before cache operations.
See [tts_cache.cpp](../../../plugins/voice_plugin/runtime/tts_cache.cpp) for the
cache implementation.

The former cache clear and reset tools were retired with the provider
migration. The [historical cache reference](../../development/history/voice/legacy-cache-commands.md)
records their earlier behavior.

# Voice provider — API v10

The DLL owns microphone capture, silence detection, Whisper contexts, transcription
workers, wake-word detection, TTS providers, Python bridge processes, synthesis and
playback, audio device queries, and cached audio. Native code lives in `runtime/`.
The Coqui and CosyVoice bridges live in `python/`.

## Breaking changes

The host `voice_service`, `GrimVoiceOperation`, `queue_tts`, `stop_tts`,
`is_speaking`, and `GrimVoiceParams` ABI entries are removed. All plugins must be
rebuilt for API v10. No host voice exports or compatibility wrappers remain.

API v10 retired the old voice tool names, including the `nevermind` and
`create_embedding` placeholders, the cache clear and reset wrappers, and the
embedding list wrapper. Native synthesis, caching, and device queries remain
inside the provider. Use `voice.stop` to stop the runtime.

There is no startup greeting, model warmup, implicit precaching, automatic
speech of command results, direct popup reaction, or settings side effect.
Keyboard wake remains an application UI action; it no longer captures speech.
Wake detection reports a wake event; it does not capture or dispatch a command.
Streaming reports transcripts; it does not call AI, access session history, or
write memory. Application consumers must explicitly route these outputs.

## Lifecycle and configuration

Loading the DLL registers its tools and an idle status resource. This step
leaves audio devices, models, subprocesses, and the cache alone. Pass the
desired configuration explicitly instead of relying on the host's
`ai_config.json`.

```json
{"root":"D:/G.R.I.M","voice":{"engine":"cosyvoice","speaker":"grim","language":"en"},"whisper":{"whisper_model":"ggml-base.en.bin","language":"en"}}
```

Call `voice.configure` with an existing absolute root directory and optional
`voice`, `whisper`, and `wake` objects. Voice/Whisper fields retain the primitive
configuration names; CosyVoice paths and reference audio/text are nested under
`voice.cosyvoice`. Paths default relative to the explicitly configured root.
Coqui's Python bridge runs with that root as its working directory.
Reconfiguring stops the previous runtime. The new configuration is kept in
memory.

`voice.tts.start` explicitly initializes the selected provider and its cache.
`voice.capture` / `voice.stream.start` explicitly load Whisper and acquire input.
Only one of capture, streaming or wake listening may use the microphone at once.
Optional Porcupine support requires local SDK binaries and explicit
`wake.access_key`, `wake.model`, and `wake.keyword`; no embedded credential remains.

## Tools

All tools accept JSON objects and currently use Debug classification.

| Tool | Behavior |
|---|---|
| `voice.status` | Current status and the latest 64 transcript/wake/error events, each with a monotonic sequence number. |
| `voice.configure` | Explicit configuration described above. |
| `voice.capture` | Capture one bounded utterance and return a transcript event; does not execute text. |
| `voice.stream.start` / `voice.stream.stop` | Start/stop continuous transcription. |
| `voice.tts.start` | Initialize the configured TTS provider. |
| `voice.speak` | Queue `text` for speech. A completed call means the request is in the queue. Check status to see when playback finishes. |
| `voice.synthesize` | Synthesize `text` to a file without playback; optional `speaker`, `language`, `rate`, `pitch`. Provider capabilities apply. |
| `voice.play` | Play a WAV at `path`; waits for playback completion. |
| `voice.stop` | Stop all workers, playback and models; keep configuration. |
| `voice.precache` | Generate common phrases synchronously. Wait for the speech queue to stop, then resume it after generation. |
| `voice.wake.start` / `voice.wake.stop` | Start/stop wake-word detection. |
| `voice.devices` | Enumerate audio devices. This initializes PortAudio. |
| `voice.cache.status` | Read cache statistics. |

Tool calls refresh the copied `voice.status` resource. Poll `voice.status`
for new streaming output. The event list is bounded and is not saved.
No C++ pointers, Whisper contexts, UI objects or memory references cross the ABI.

Precaching has no detached worker. Shutdown joins transcription, wake and speech
workers before releasing models, subprocesses and audio resources. The operation that owns playback stops its stream. A native or model call can
delay shutdown, so callers cannot rely on a fixed cancellation deadline. Loading the plugin alone does not test backend availability.

## Validation

### Windows native dependencies

The host loads private plugin copies with a restricted DLL search path: the
application directory, plugin source directory, Windows system directories,
and explicitly registered dependency directories.
`PATH` alone does not make the CUDA toolkit DLLs available to this loader.
The Whisper dependency chain includes `ggml-cuda.dll`, `cudart64_*.dll`,
`cublas64_*.dll`, and `cublasLt64_*.dll` in CUDA-enabled builds.
For Windows CUDA-enabled hosts, CMake records `CUDAToolkit_BIN_DIR` in the
loader. Each native plugin load temporarily registers that exact directory
with `AddDllDirectory`, then removes the registration on success or failure.
No CUDA DLL copies or unrestricted `PATH` searches are needed. The toolkit
must remain installed at that location and match the deployed GGML binaries.
A missing toolkit directory is an explicit load error. Reconfigure and rebuild
the host when changing toolkit locations; changing `CUDA_PATH` alone after
building does not change the recorded directory. CPU-only builds do not
register or require a CUDA directory.

When the loader rejects a DLL, it reports the platform error and the attempted
path. Win32 error 126 can mean a dependency of the plugin is missing even when
the plugin file is present. Error 127 means an imported procedure is missing.
Error 193 indicates an invalid binary format.

`tests\run_plugin_loader.ps1` exercises scoped dependency discovery and cleanup
with tiny fixture DLLs; it does not build or run the application or voice runtime.

```powershell
cmake -S plugins/voice_plugin -B .codex-build/voice-owned -G "Visual Studio 17 2022" -A x64 -DGRIM_DEPLOY_PLUGINS=OFF -DGRIM_VOICE_PROVIDER_TESTS=ON
cmake --build .codex-build/voice-owned --config Release --target voice_plugin voice_provider_tests --parallel 4
# This direct-load test uses PATH; the host plugin loader does not.
# Put existing native dependency DLL directories on PATH.
ctest --test-dir .codex-build/voice-owned -C Release --output-on-failure
```

The DLL test checks ABI rejection, idle initialization, configuration without
opening devices, invalid requests, repeated stops and reloads, and publication
failure. On Windows it also starts, stops, and restarts the SAPI speech queue
using a private temporary cache and an empty queue.
It does not record audio, play sound, execute inference, or start Python bridges.
Windows is the validated build; Apple and optional Porcupine paths require their
platform/SDK validation. No host build or deployment is part of this migration.

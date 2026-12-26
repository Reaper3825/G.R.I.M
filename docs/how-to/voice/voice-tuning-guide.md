# Tune recognition and synthesis

Use the voice provider's explicit configuration and tools to compare captured
transcripts or synthesized audio while changing one setting at a time.

## Prerequisites

- A loaded [voice provider](../../../plugins/voice_plugin/README.md), a local
  Whisper model, and a microphone for recognition.
- An installed synthesis provider and its required local assets for TTS. For
  CosyVoice, see [local runtime setup](fun-cosyvoice-local.md).
- A caller that can invoke JSON tools.

## Tune recognition

1. Invoke `voice.configure` with an existing absolute repository root and the
   desired `voice` and `whisper` objects. Set the Whisper model and language.
2. Call `voice.devices` to inspect the available input devices.
3. Call `voice.capture` with `{}` and speak a short representative sentence.
   Compare the transcript event in the result with the intended words.
4. Adjust the relevant field and repeat the same capture. Reconfiguration stops
   the previous runtime, so send the complete desired configuration each time.

| Symptom | Fields to inspect |
|---|---|
| Microphone unavailable | `voice.input_device_index` |
| Speech cut off early | `voice.silence_threshold`, `voice.silence_timeout_ms`, `whisper.min_speech_ms`, `whisper.min_silence_ms` |
| Capture ends before speech | `whisper.max_listening_ms` |
| Incorrect transcript | `whisper.language`, `temperature`, `initial_prompt` |

The [one-shot capture implementation](../../../plugins/voice_plugin/runtime/voice.cpp)
uses greedy decoding. Streaming has its own settings in
[voice_stream.cpp](../../../plugins/voice_plugin/runtime/voice_stream.cpp).
Stop streaming or wake listening before starting a one-shot capture.

## Tune synthesis

1. Configure the desired TTS engine and its provider-specific settings using
   `voice.configure`.
2. Call `voice.tts.start` with `{}`.
3. Call `voice.synthesize` with a short text and optional `speaker`,
   `language`, `rate`, and `pitch` fields.
4. Inspect the returned audio path and compare samples using the same text.
   Each provider defines which controls it supports.
5. Call `voice.stop` after the comparison to release active workers and models.

Use the [voice provider reference](../../../plugins/voice_plugin/README.md#tools)
for tool behavior and the [cache reference](../../reference/voice/cache-commands-implementation.md)
for cache statistics and precaching.

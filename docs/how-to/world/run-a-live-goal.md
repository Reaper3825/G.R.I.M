# Run a Live World Goal

Use World Lab to start a manual Goal attempt or run Qwen against the same Live session. Open **Training Control → World Lab → Live**. Choose the intended execution mode before starting. See [Live World](../../reference/world/live-world.md#production-and-sandbox) for the data-source boundary.

## Start with a course Goal

Choose a course and Goal, then select **Start Goal**. The session returns to
System Hub with a fresh attempt. The briefing starts with the ConceptBlock prompt
and lists the Goal target, success criteria, and constraints. Use `look` at the
hub to read it again. In Sandbox mode the attempt uses the assigned profile
when available and the configured profile otherwise.

## Run a Goal with Qwen

On Windows, GRIM starts Ollama automatically when the local API is unavailable.
Install the Ollama CLI and the `qwen3.5:9b-q4_K_M` model before running a Goal.
Select **Sandbox mode**, choose a Goal, and select **Run Qwen** to load Qwen on
its first inference request. Qwen drives the same host-owned Live world and staged Sandbox
used by manual commands. It can continue an open attempt for the selected Goal.
Starting a fresh attempt or changing the execution mode resets the room,
action history, and Sandbox copy.
Without a selected course, the demo inspects a working directory and returns to
System Hub.

## Monitor and save the attempt

1. Open **Model turns** to inspect the input, replies, session actions, and resulting checks.
2. Use **Stop Qwen** to stop new submissions when needed; the accepted action is recorded after it settles.
3. Choose **Save capture** to retain the world history and, for Qwen, the raw model turn capture.
4. Inspect the attempt verdict and check statuses. An uncovered requirement remains unverified. See the [Goal attempt contract](../../reference/world/live-world.md#run-a-goal-with-qwen) for termination and grading behavior.

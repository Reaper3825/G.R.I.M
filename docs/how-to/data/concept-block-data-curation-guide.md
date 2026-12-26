# Prepare and review structured ConceptBlock data

Use this procedure to prepare structured reasoning examples for a curriculum
and review them before import. The
[reasoning data contract](../../reference/data/grim-reasoning-data-contract.md)
defines the canonical field order, supplied-state boundary, span semantics,
evidence, and supervision policy.

## Prerequisites

- Identify the curriculum and the reasoning behavior the examples should teach.
- Read the contract for each field you intend to populate.
- For environment tasks, identify the Goal and an available world or profile.
  See [World Lab](../world/world-lab.md) for environment assignment.

## Prepare an example

1. Write the prompt and Goal using the semantics of the
   [model-visible spans](../../reference/data/grim-reasoning-data-contract.md#4-semantic-contract-for-each-model-visible-span).
   Describe the intended terminal state, success criteria, and constraints.
2. Include only state that is available before generation. Keep evidence
   for automatic checks separate from model-facing text. Follow the
   [inference prefix and supervision contract](../../reference/data/grim-reasoning-data-contract.md#3-inference-prefix-versus-learned-continuation).
3. Author the continuation in the canonical training order. Include phases as
   appropriate for the task, and use actual permitted feedback for environment
   actions. Follow the [state-transition invariants](../../reference/data/grim-reasoning-data-contract.md#5-state-transition-invariants-for-training-examples).
4. Review the final Answer against the Goal. Verify completion independently
   from answer-span termination.

## Verify and persist

1. Apply the [data-example review checklist](../../reference/data/grim-reasoning-data-contract.md#9-data-example-review-checklist).
2. Check the example's field values, canonical rendering and annotations using
   the current schema and renderer described in the contract.
3. Use DataHub's existing catalog authoring and import paths to persist the
   reviewed examples and assign them to the intended curriculum. The
   [runtime dataset stream](../../reference/data/runtime-dataset-stream.md)
   describes the shared catalog and revision checks.
4. Confirm that the expected ConceptBlock IDs and course membership are visible
   in the catalog. Resolve validation or stale-revision errors before proceeding.

## Historical imports

The [legacy curation guide](../../development/history/data/legacy-concept-block-curation.md)
records the earlier numeric register-machine format and examples. Consult the
current contract for supported legacy storage fields and migration semantics.

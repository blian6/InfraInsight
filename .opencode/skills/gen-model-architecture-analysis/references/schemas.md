# JSON Schemas

Documentation for the JSON files used by this skill (per the skill-creator
workflow). All files live under `evals/`.

## `evals/evals.json` — test cases (prompts)

```json
{
  "skill_name": "gen-model-architecture-analysis",
  "evals": [
    {
      "id": 1,
      "prompt": "User's task prompt",
      "expected_output": "Description of expected result",
      "assertions": [
        {
          "name": "descriptive-assertion-name",
          "text": "human-readable description",
          "passed": false,
          "evidence": "filled at grading time"
        }
      ],
      "files": []
    }
  ]
}
```

- `assertions` is optional but encouraged for objectively checkable outputs
  (diagram conventions, file naming, section presence). Keep assertions
  programmatically verifiable where possible.

## `evals/trigger-evals.json` — description trigger eval set

Used for optimizing the frontmatter `description` (should-trigger vs
should-not-trigger). Saved as a plain array:

```json
[
  { "query": "the user prompt", "should_trigger": true },
  { "query": "an adjacent but unrelated prompt", "should_trigger": false }
]
```

- Should-trigger (8–10): realistic prompts that must invoke the skill, including
  different phrasings and cases where the user doesn't name the skill.
- Should-not-trigger (8–10): near-misses that share keywords but need a different
  tool (general code review, single-function questions, non-generative repos).

## `eval_metadata.json` — per test case (in eval-run workspaces)

```json
{
  "eval_id": 0,
  "eval_name": "descriptive-name",
  "prompt": "The user's task prompt",
  "assertions": []
}
```

## `grading.json` — per run (in eval-run workspaces)

```json
{
  "assertions": [
    { "text": "...", "passed": true, "evidence": "..." }
  ]
}
```

Use exactly the fields `text`, `passed`, `evidence`.

## `timing.json` — per run

```json
{ "total_tokens": 84852, "duration_ms": 23332, "total_duration_seconds": 23.3 }
```

## `benchmark.json` — aggregated (optional; only if running the eval loop)

Aggregated pass rates, mean ± stddev, and time/token deltas per configuration
(with_skill / baseline). Only needed if the skill-creator eval loop is run.

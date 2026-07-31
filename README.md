# omp-structured

Constrained decoding and enforced tool-call ordering for [oh-my-pi](https://github.com/can1357/oh-my-pi) with a local llama.cpp server.

Two subsystems, one status line:

- **Output constraints.** A GBNF grammar, a regular expression, a literal choice set, or a JSON Schema is stamped onto the outgoing provider request, so llama.cpp constrains decoding from the very first token. The produced text is then re-validated locally and, if it still fails, repaired.
- **Tool flows.** An ordered sequence of tool calls is declared up front — by you in a small DSL, or by the model itself through a forced schema-constrained `declare_tool_plan` call — and enforced for the rest of the run. Out-of-order calls are blocked with an explanation; in hard mode the disallowed tools are removed from the schema entirely.

The companion project [omp-samplers](https://github.com/Hellisotherpeople/omp-samplers) chooses *how* tokens are sampled. This one chooses *which* tokens are legal, and *in what order* the agent is allowed to act.

## How it works

### Output constraints

The active constraint compiles to exactly one of `grammar` or `response_format` on the outgoing request body. llama.cpp then masks every token that cannot continue a legal string.

| Kind | Channel | Notes |
| --- | --- | --- |
| `json` | `grammar` | Any well-formed JSON value. |
| `json-object` | `grammar` | A JSON object. |
| JSON Schema | `response_format: {type: "json_schema"}` | llama.cpp compiles the schema to a grammar server-side. |
| `choice:a\|b\|c` | `grammar` | One of a fixed set of literals. |
| `re:<pattern>` | `grammar` | Compiled to GBNF locally. |
| `gbnf:<text>` / `@file.gbnf` | `grammar` | Passed through after a `root ::=` check. |

`json-object` deliberately does **not** use `response_format: {"type": "json_object"}`. Stock llama.cpp treats that as an unenforced hint and will answer in prose anyway; a grammar is hard-enforced. `json_schema` *is* enforced, so it uses `response_format`.

A constraint that forces prose or JSON also forbids the token sequence that starts a tool call, which would deadlock an agent loop. `when` decides how that is avoided:

- `answer` (default) — constrain, and set `tool_choice: "none"` so this request is an answer turn. Always takes effect, never mangles a tool call.
- `tool-free` — constrain only requests that already carry no tools. Safe inside a loop, but with tools enabled it rarely fires.
- `always` — constrain everything. For grammars that leave room for a tool call, or for a provider with no tools at all.

`scope` decides how long it stays armed: `once` (default, the next request only), `turn`, or `session`.

A constrained request also has thinking turned off. A grammar describes the final answer, so it forbids the `<think>` prefix a reasoning model opens with; llama.cpp still expects that channel and files the whole constrained output under `reasoning_content`, leaving `content` empty. The answer disappears from the harness entirely — on b9610, `root ::= "yes" | "no"` returns `content: "yes"` with thinking off and `content: ""` with it on.

### Local re-validation and repair

Grammar enforcement is a server-side promise. When the constraint is a JSON Schema, the extension also parses the answer and checks it against the schema itself — the same subset llama.cpp compiles, plus the keywords it declines to enforce. On a mismatch it sends one repair turn naming each violation and embedding the schema. `/constrain validate off` disables it.

### Tool flows

A flow is a sequence of steps in this DSL:

```text
read+ -> (grep|glob)* -> edit+ -> bash? -> !web_search
```

- Steps are separated by `->`, `,` or `;`.
- A step is one tool, an alternation `(a|b|c)`, or `*` for "any tool".
- Repetition: `tool` (once), `tool?`, `tool*`, `tool+`, `tool{2}`, `tool{2,}`, `tool{1,3}`.
- `!tool` forbids a tool for the whole run.

Enforcement has two layers:

1. **Soft** (always on). The `tool_call` event blocks an out-of-order call and returns the reason to the model, which reads as a tool error and self-corrects: *"tool flow step 1/3 requires read+ (0 of 1 done) before edit may run. Expected next: read+."*
2. **Hard** (`/toolflow hard on`). The active tool set is narrowed to what the flow permits right now, so disallowed tools are absent from the schema the model decodes against. This is the tool-level equivalent of a grammar: the illegal call is unrepresentable rather than rejected after the fact. The original tool set is restored when the run ends.

`mode` decides what happens to tools the flow never mentions: `order` (default) lets them run at any time and only sequences the tools it names; `exclusive` rejects them. `complete` decides what happens after the last step: `free` (default) or `strict`, which forbids any further tool call and pushes the model to answer.

### Model-authored plans

`/toolflow auto` adds a planning prelude to the normal agent loop:

1. `before_agent_start` activates an internal `declare_tool_plan` tool.
2. The first provider request carries only the planning instructions, an extension-authored envelope holding the current task as inert JSON data, and that one forced tool. The raw task is never presented as an instruction to answer during planning; the normal agent context returns for the answer.
3. The tool's schema enumerates exactly the tools this session has, so the model cannot plan around a tool that does not exist. The local validator then re-checks arity, ordering values, and tool ownership.
4. The validated plan becomes the enforced flow for the rest of the run, hard-narrowed if hard mode is on.

The model commits to an order and is then held to it. If it returns an invalid payload the run continues unconstrained rather than failing.

Like the sampler router this is a separate request, for the same reason: a plan cannot govern the tokens that generate it. The planning turn runs inside omp's normal agent loop, so it obeys the agent's cancellation lifecycle rather than the extension-handler deadline, uses greedy sampling with thinking disabled, and sends `cache_prompt: true`.

## Requirements

oh-my-pi with a local llama.cpp provider configured as `api: openai-completions`. Tested with omp 17.0.7 against llama.cpp `b9610`.

Tool flows work with any provider — they are enforced entirely on omp's side. Output constraints need a provider that honors `grammar` or `response_format`; by default they are only applied to llama.cpp-style providers, which `/structured` can widen.

## Install

```sh
omp install github:Hellisotherpeople/omp-structured
```

Or clone into the omp user extensions directory and restart omp:

```sh
git clone https://github.com/Hellisotherpeople/omp-structured.git ~/.omp/agent/extensions/omp-structured
```

You can also load it for one run with `omp --extension /path/to/omp-structured/index.ts`, or add it to the `extensions` list in `~/.omp/agent/config.yml`.

## Usage

`/structured` opens the combined menu; `/constrain` and `/toolflow` open their own. The footer shows the active constraint, the flow, and a cursor marking the current step.

```text
/constrain                     open the preset picker
/constrain yes-no              apply a preset
/constrain re:v[0-9]+\.[0-9]+  compile a regex to GBNF
/constrain choice:red|green    one of a fixed set of literals
/constrain @schema.json        load a JSON Schema from a file
/constrain gbnf:root ::= "hi"  hand-written GBNF
/constrain scope once|turn|session
/constrain when answer|tool-free|always
/constrain validate on|off     local re-validation and repair
/constrain show                full status
/constrain off
/schema @verdict.json          shorthand; with no argument, opens an editor
```

```text
/toolflow                              open the menu
/toolflow read+ -> edit+ -> bash       set a flow from the DSL
/toolflow preset read-before-write     apply a bundled flow
/toolflow auto                         let the model declare and commit to a plan
/toolflow hard on|off                  remove disallowed tools from the schema
/toolflow mode order|exclusive         sequence named tools, or allow only named tools
/toolflow complete free|strict         what may run after the last step
/toolflow keep todo,goal               tools hard mode must never remove
/toolflow reset                        rewind the cursor to the first step
/toolflow show
/toolflow off
```

Everything persists to `structured-profile.json` in the omp agent directory, so it survives restarts.

### Non-interactive runs

```sh
omp -p --constrain verdict "Does this diff introduce a race?"
omp -p --toolflow "(read|grep)+ -> edit+ -> bash+" --toolflow-hard "Fix the failing test"
OMP_CONSTRAIN=json-object OMP_TOOLFLOW='read+ -> !write' omp -p "Summarize the config"
```

| Flag | Environment | Value |
| --- | --- | --- |
| `--constrain` | `OMP_CONSTRAIN` | a preset name, `re:<regex>`, `choice:a\|b`, `@schema.json`, or `gbnf:<text>` |
| `--toolflow` | `OMP_TOOLFLOW` | a preset name or DSL text |
| `--toolflow-hard` | `OMP_TOOLFLOW_HARD` | turn on hard enforcement |
| — | `OMP_TOOLFLOW_MODE` | `order` or `exclusive` |
| — | `OMP_TOOLFLOW_COMPLETE` | `free` or `strict` |

None of them touch the stored profile.

## Constraint presets

| Preset | Output |
| --- | --- |
| `json` | Any well-formed JSON value. |
| `json-object` | A JSON object. |
| `yes-no` | Exactly `yes` or `no`. |
| `line` | One line of prose, no newlines, ≤ 400 chars. |
| `integer` | A bare integer. |
| `number` | A bare decimal number. |
| `commit-message` | A Conventional Commits subject line. |
| `bullets` | A markdown bullet list, 1–12 items. |
| `verdict` | `{ pass: boolean, reason: string }` — for review and judge turns. |
| `file-list` | `{ files: string[] }` — for discovery turns. |
| `patch-plan` | `{ changes: [{ file, rationale }] }` — for edit planning. |

## Flow presets

| Preset | Flow |
| --- | --- |
| `read-before-write` | `(read\|grep\|glob)+ -> (edit\|write)+ -> bash*` |
| `explore-plan-act` | `(grep\|glob\|read)+ -> todo -> (edit\|write)+ -> bash+` |
| `verify-after-edit` | `(read\|grep\|glob)* -> (edit\|write)+ -> bash+` (strict) |
| `read-only` | `(read\|grep\|glob\|web_search)+ -> !edit -> !write -> !bash` |
| `tdd` | `write -> bash -> (edit\|write)+ -> bash+` (strict) |
| `strict-pipeline` | `read+ -> edit+ -> bash+` (exclusive, strict) |

Preset flows use the stock omp tool names. Rename the steps if your session exposes different tools; `/toolflow show` lists what the flow expects next.

## The regex subset

`re:` patterns compile to GBNF locally, so only what a context-free grammar can express is accepted:

- Supported: literals, `.`, character classes including negation and ranges, `\d \w \s \D \W \S`, `\n \r \t \f \v \0`, `\xNN`, `\uNNNN`, escaped metacharacters, groups `(…)` and `(?:…)`, alternation, and `* + ? {n} {n,} {n,m}`.
- Anchors `^` and `$` are accepted at the ends of the pattern and ignored — a GBNF root is already anchored.
- Lazy and possessive quantifiers are accepted and treated as greedy; a grammar has no notion of match preference.
- Rejected with an explanation: lookaround, backreferences, `\b`, named groups, and Unicode property escapes.

A literal `-` inside a character class is emitted as `\x2D`, not `\-`. llama.cpp does not recognize `\-`, fails to parse the rule, and then **silently discards the whole grammar** and answers unconstrained — the most annoying possible failure mode, and the reason `e2e/grammar-live.ts` verifies output shape rather than HTTP status.

## How the request is modified

Not through `before_provider_request`, which is the obvious place and does not work here. The `openai-completions` provider fires that hook without awaiting it and discards its return value:

```ts
options?.onPayload?.(params, model);
...
await postOpenAIStream({ ..., body: params });   // JSON.stringify(params)
```

omp's extension runner awaits each handler in turn, so only the handler that runs before its first `await` mutates `params` before it is serialized. Whichever extension is registered first wins and every later one silently loses its edit. Reproduced on omp 17.0.7: identical runs land the grammar with this extension loaded first and drop it when loaded second — which is exactly what happens once omp-samplers is also installed.

So the rewrite happens on the serialized body in a `globalThis.fetch` wrapper instead. That is order-independent and composes on top of whatever other extensions did to the payload object, since it runs last. The wrapper is inert unless a constraint is armed or the planning prelude is running, and it only touches `POST` requests to a `/chat/completions` path whose JSON body carries `messages`, `model`, and — unless you have widened the scope to all models — the exact model id of the current run. Everything else is passed straight through. `request.ts` holds the decision logic as a pure function; the wrapper only parses, calls it, and re-serializes.

If a future omp awaits the hook and honors its result for `openai-completions`, this collapses back into a normal `before_provider_request` handler.

## Caveats

- A grammar is enforced per HTTP request. llama.cpp fixes it when generation starts, so a constraint cannot be introduced or lifted mid-answer.
- Constraining a tool-carrying request (`when always`) with a grammar that has no room for a tool call will make the model unable to call tools on that turn. `answer` exists to make that explicit rather than accidental.
- Hard enforcement never narrows the tool set to nothing; if a flow would leave the model with zero tools, the full set is restored and soft blocking carries the run.
- Very high sampling temperatures make grammar-constrained JSON valid but semantically poor. Pair this with a restrictive sampler if you run hot.

## Development

```sh
bun test                          # unit tests for the pure modules
bunx tsc --noEmit                 # typecheck against the omp extension API
bun run e2e/run-omp.ts            # drive a real omp process against a scripted provider
bun run e2e/grammar-live.ts       # every constraint against a live llama.cpp server
```

`constraints.ts`, `toolflow.ts`, `schema.ts` and `request.ts` have no omp imports, so grammar compilation, flow enforcement, validation and request rewriting are all testable without booting the agent.

The two e2e suites cover what unit tests cannot:

- `e2e/run-omp.ts` boots a scripted OpenAI-compatible provider (`e2e/mock-provider.ts`), runs `omp -p` against it with the extension loaded, and asserts on both the request bodies the provider received and the events an observer extension saw inside omp. Deterministic, no GPU, and it is what caught the `before_provider_request` ordering problem above.
- `e2e/grammar-live.ts` sends prompts that *invite* a violation to a real llama.cpp server and then checks the shape of what came back. Checking the response rather than the status code is the only way to catch a grammar the server quietly dropped.

## License

MIT. See [LICENSE](LICENSE).

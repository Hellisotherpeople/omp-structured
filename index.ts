/**
 * Structured and constrained generation for oh-my-pi.
 *
 * Two independent subsystems share one profile and one status line:
 *
 *   1. Output constraints. A GBNF grammar, a regex, a literal choice set or a
 *      JSON Schema is stamped onto the outgoing provider request, so llama.cpp
 *      constrains decoding from the first token. Optionally the produced text
 *      is re-validated locally and repaired.
 *
 *   2. Tool flows. An ordered sequence of tool calls is declared up front —
 *      either by you in a small DSL, or by the model itself through a forced
 *      schema-constrained `declare_tool_plan` call — and then enforced for the
 *      rest of the run. Out-of-order calls are blocked with an explanation; in
 *      hard mode the disallowed tools are removed from the schema entirely.
 *
 * Entry points (type `/` to see them):
 *   /structured   - combined status and menu
 *   /constrain    - pick or configure the output constraint
 *   /toolflow     - set, plan, or enforce the tool order
 *   /schema       - load a JSON Schema from a file or inline JSON
 *
 * Config persists to  $PI_CODING_AGENT_DIR/structured-profile.json  (default
 * ~/.omp/agent/structured-profile.json).
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type {
	ExtensionAPI,
	ExtensionCommandContext,
	ExtensionContext,
} from "@oh-my-pi/pi-coding-agent";
import {
	compileConstraint,
	CONSTRAINT_PRESETS,
	type ConstraintScope,
	type ConstraintSpec,
	type ConstraintTarget,
	describeConstraint,
	findPreset,
} from "./constraints";
import {
	isChatCompletionsUrl,
	type RewritePlan,
	rewriteSerializedBody,
} from "./request";
import {
	buildRepairMessage,
	parseSchemaText,
	validateResponse,
} from "./schema";
import {
	allowedTools,
	buildPlannerPrompt,
	buildPlannerSchema,
	createFlowState,
	DEFAULT_MAX_PLAN_STEPS,
	describeExpectation,
	describeFlow,
	evaluateToolCall,
	findFlowPreset,
	FLOW_PRESETS,
	type FlowCompletion,
	type FlowMode,
	type FlowState,
	flowToSource,
	isFlowSatisfied,
	parseToolFlow,
	parseToolPlan,
	preparePlannerRequest,
	removePlannerTool,
	type ToolFlow,
} from "./toolflow";

const PLANNER_TOOL_NAME = "declare_tool_plan";
const PLANNER_MAX_TOKENS_WITH_RATIONALE = 512;
const PLANNER_MAX_TOKENS_WITHOUT_RATIONALE = 384;

// ---------------------------------------------------------------------------
// Profile + persistence
// ---------------------------------------------------------------------------

interface ConstraintProfile {
	enabled: boolean;
	spec: ConstraintSpec;
	scope: ConstraintScope;
	target: ConstraintTarget;
	/** Re-validate the answer locally and ask for a repair when it fails. */
	validate: boolean;
	maxRepairs: number;
}

interface FlowProfile {
	enabled: boolean;
	source: string;
	mode: FlowMode;
	onComplete: FlowCompletion;
	/** Narrow the active tool set, not just block calls after the fact. */
	hard: boolean;
	/** Let the model declare its own plan before the run starts. */
	auto: boolean;
	includeRationale: boolean;
	/** Tools hard mode may never remove. */
	keep: string[];
}

interface Profile {
	constraint: ConstraintProfile;
	flow: FlowProfile;
	applyToAllModels: boolean;
}

const AGENT_DIR =
	process.env.PI_CODING_AGENT_DIR || path.join(os.homedir(), ".omp", "agent");
const STORE = path.join(AGENT_DIR, "structured-profile.json");

function defaultProfile(): Profile {
	return {
		applyToAllModels: false,
		constraint: {
			enabled: false,
			spec: { kind: "off" },
			// One-shot answer turns are what `/constrain yes-no` is almost always
			// asking for; longer-lived scopes are opt-in because a grammar left
			// armed across an agent loop can starve tool calls.
			scope: "once",
			target: "answer",
			validate: true,
			maxRepairs: 1,
		},
		flow: {
			enabled: false,
			source: "",
			mode: "order",
			onComplete: "free",
			hard: false,
			auto: false,
			includeRationale: true,
			keep: [],
		},
	};
}

function loadProfile(): Profile {
	const base = defaultProfile();
	try {
		const raw = JSON.parse(fs.readFileSync(STORE, "utf8")) as Partial<Profile>;
		return {
			applyToAllModels:
				typeof raw.applyToAllModels === "boolean"
					? raw.applyToAllModels
					: base.applyToAllModels,
			constraint: { ...base.constraint, ...(raw.constraint ?? {}) },
			flow: { ...base.flow, ...(raw.flow ?? {}) },
		};
	} catch {
		return base;
	}
}

let profile = loadProfile();

function save(): void {
	try {
		fs.mkdirSync(AGENT_DIR, { recursive: true });
		fs.writeFileSync(STORE, JSON.stringify(profile, null, 2));
	} catch {
		/* best effort */
	}
}

// ---------------------------------------------------------------------------
// Runtime state
// ---------------------------------------------------------------------------

/** The flow being enforced right now — user-authored or model-authored. */
let activeFlow: ToolFlow | undefined;
let flowState: FlowState = createFlowState();
let flowSource: "manual" | "model" = "manual";
let lastPlanReason = "";
let lastFlowError: string | undefined;
let blockedCount = 0;

let plannerPending = false;
let plannerIncludeRationale = true;
let plannerStartedAt = 0;
let lastPlannerMs = 0;

/** Tool set captured before hard mode narrowed it. */
let toolsBeforeNarrowing: string[] | undefined;

/** The model the current run is addressed to, used to scope the rewrite. */
let activeModelId: string | undefined;
let activeModelIsLocal = false;

/** Consumed by `scope: "once"` after a single request. */
let constraintArmed = false;
let repairsUsed = 0;
/** True between scheduling a repair turn and that turn starting. */
let repairPending = false;
let lastConstraintError: string | undefined;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function looksLikeLlama(ctx: ExtensionContext): boolean {
	const provider = (ctx.model?.provider ?? "").toLowerCase();
	const id = (ctx.model?.id ?? "").toLowerCase();
	return (
		provider.includes("llama") ||
		provider.includes("local") ||
		provider.includes("lm-studio") ||
		provider.includes("vllm") ||
		id.includes("qwen") ||
		id.includes("neo")
	);
}

function constraintActive(): boolean {
	return profile.constraint.enabled && profile.constraint.spec.kind !== "off";
}

function flowActive(): boolean {
	return profile.flow.enabled && activeFlow !== undefined;
}

function summarize(): string {
	const parts: string[] = [];
	if (constraintActive())
		parts.push(
			`⊨ ${describeConstraint(profile.constraint.spec)}${
				profile.constraint.scope === "once" ? " (once)" : ""
			}`,
		);
	if (plannerPending) parts.push("⇉ planning…");
	else if (flowActive() && activeFlow)
		parts.push(
			`⇉ ${describeFlow(activeFlow, flowState)}${profile.flow.hard ? " [hard]" : ""}`,
		);
	else if (profile.flow.auto) parts.push("⇉ auto");
	if (parts.length === 0) return "structured: off";
	return `structured: ${parts.join("  ")}`;
}

function refreshStatus(ctx: ExtensionContext): void {
	try {
		ctx.ui.setStatus("structured", summarize());
	} catch {
		/* no UI (print/rpc mode) */
	}
}

function detailedSummary(): string {
	const constraint = profile.constraint;
	const flow = profile.flow;
	const lines = [
		summarize(),
		"",
		"output constraint",
		`  spec:      ${describeConstraint(constraint.spec)}`,
		`  enabled:   ${constraint.enabled ? "yes" : "no"}`,
		`  scope:     ${constraint.scope}`,
		`  applies to: ${
			constraint.target === "always"
				? "every request (may block tool calls)"
				: constraint.target === "answer"
					? "every request, forced to an answer turn (tool_choice: none)"
					: "tool-free requests only"
		}`,
		`  validate:  ${constraint.validate ? `yes, up to ${constraint.maxRepairs} repair${constraint.maxRepairs === 1 ? "" : "s"}` : "no"}`,
	];
	if (lastConstraintError) lines.push(`  last error: ${lastConstraintError}`);

	lines.push(
		"",
		"tool flow",
		`  enabled:   ${flow.enabled ? "yes" : "no"}`,
		`  source:    ${activeFlow ? flowToSource(activeFlow) : flow.source || "(none)"}`,
		`  authored:  ${flowSource === "model" ? "by the model" : "by you"}`,
		`  mode:      ${flow.mode}${flow.mode === "exclusive" ? " (only listed tools may run)" : " (unlisted tools run freely)"}`,
		`  complete:  ${flow.onComplete}`,
		`  hard:      ${flow.hard ? "yes — disallowed tools are removed from the schema" : "no — out-of-order calls are blocked with an explanation"}`,
		`  auto plan: ${flow.auto ? "yes" : "no"}`,
	);
	if (flow.keep.length) lines.push(`  always keep: ${flow.keep.join(", ")}`);
	if (activeFlow)
		lines.push(`  next:      ${describeExpectation(activeFlow, flowState)}`);
	if (flowState.history.length)
		lines.push(`  history:   ${flowState.history.join(" → ")}`);
	if (blockedCount) lines.push(`  blocked:   ${blockedCount} call(s) this run`);
	if (lastPlanReason) lines.push(`  plan reason: ${lastPlanReason}`);
	if (lastPlannerMs)
		lines.push(`  plan latency: ${(lastPlannerMs / 1000).toFixed(2)}s`);
	if (lastFlowError) lines.push(`  last flow error: ${lastFlowError}`);

	lines.push(
		"",
		`applies to: ${profile.applyToAllModels ? "all models" : "local llama.cpp-style providers only"}`,
		`stored at:  ${STORE}`,
	);
	return lines.join("\n");
}

/** Read a `@path` argument, or return the text unchanged. */
function readArgumentText(argument: string): { ok: true; text: string } | { ok: false; error: string } {
	const trimmed = argument.trim();
	if (!trimmed.startsWith("@")) return { ok: true, text: trimmed };
	const file = trimmed.slice(1).replace(/^~(?=\/|$)/, os.homedir());
	try {
		return { ok: true, text: fs.readFileSync(file, "utf8") };
	} catch (error) {
		return {
			ok: false,
			error: `could not read ${file}: ${error instanceof Error ? error.message : String(error)}`,
		};
	}
}

// ---------------------------------------------------------------------------
// Extension entry point
// ---------------------------------------------------------------------------

export default function (pi: ExtensionAPI): void {
	pi.logger.debug("structured extension loaded", { store: STORE });

	pi.registerFlag("constrain", {
		type: "string",
		description:
			"Constrain output for this run: a preset name, re:<regex>, or @schema.json",
	});
	pi.registerFlag("toolflow", {
		type: "string",
		description:
			'Enforce a tool order for this run, e.g. "read+ -> edit+ -> bash"',
	});
	pi.registerFlag("toolflow-hard", {
		type: "boolean",
		description:
			"Enforce --toolflow by removing disallowed tools from the schema",
	});

	const Type = pi.typebox.Type;
	const plannerParameters = Type.Object(
		{
			steps: Type.Array(
				Type.Object(
					{
						tools: Type.Array(Type.String(), { minItems: 1, maxItems: 4 }),
						repeat: Type.Optional(Type.String()),
					},
					{ additionalProperties: false },
				),
				{ minItems: 1, maxItems: DEFAULT_MAX_PLAN_STEPS },
			),
			reason: Type.Optional(Type.String()),
		},
		{ additionalProperties: false },
	);

	// --- tool activation helpers -------------------------------------------

	async function setPlannerToolActive(enabled: boolean): Promise<void> {
		const active = pi.getActiveTools();
		const present = active.includes(PLANNER_TOOL_NAME);
		if (enabled === present) return;
		await pi.setActiveTools(
			enabled
				? [...active, PLANNER_TOOL_NAME]
				: active.filter((name) => name !== PLANNER_TOOL_NAME),
		);
	}

	function deactivatePlannerTool(): void {
		void setPlannerToolActive(false).catch((error) => {
			pi.logger.warn("could not deactivate the tool planner", {
				error: error instanceof Error ? error.message : String(error),
			});
		});
	}

	/** Snapshot the user's tool set the first time hard mode narrows it. */
	function captureToolBaseline(): string[] {
		if (!toolsBeforeNarrowing)
			toolsBeforeNarrowing = pi
				.getActiveTools()
				.filter((name) => name !== PLANNER_TOOL_NAME);
		return toolsBeforeNarrowing;
	}

	async function restoreTools(): Promise<void> {
		if (!toolsBeforeNarrowing) return;
		const restore = toolsBeforeNarrowing;
		toolsBeforeNarrowing = undefined;
		await pi.setActiveTools(restore);
	}

	/** Narrow the active tool set to what the flow permits right now. */
	async function applyHardNarrowing(ctx: ExtensionContext): Promise<void> {
		if (!profile.flow.hard || !activeFlow || !flowActive()) return;
		const baseline = captureToolBaseline();
		const permitted = new Set(allowedTools(activeFlow, flowState, baseline));
		for (const tool of profile.flow.keep) if (baseline.includes(tool)) permitted.add(tool);
		const next = baseline.filter((tool) => permitted.has(tool));
		const current = pi.getActiveTools().filter((n) => n !== PLANNER_TOOL_NAME);
		if (
			next.length === current.length &&
			next.every((tool, i) => tool === current[i])
		)
			return;
		if (next.length === 0) {
			// Never leave the model with zero tools: that reads as a broken
			// harness rather than "the flow is finished".
			pi.logger.debug("tool flow permits no tools; restoring the full set");
			await restoreTools();
			return;
		}
		pi.logger.debug("tool flow narrowed the active tool set", {
			from: current.join(","),
			to: next.join(","),
		});
		await pi.setActiveTools(next);
		refreshStatus(ctx);
	}

	// --- flow lifecycle ------------------------------------------------------

	function setFlowFromSource(
		source: string,
		origin: "manual" | "model" = "manual",
	): { ok: true } | { ok: false; error: string } {
		const parsed = parseToolFlow(source, {
			mode: profile.flow.mode,
			onComplete: profile.flow.onComplete,
		});
		if (!parsed.ok) {
			lastFlowError = parsed.error;
			return parsed;
		}
		activeFlow = parsed.flow;
		flowState = createFlowState();
		flowSource = origin;
		profile.flow.source = parsed.flow.source;
		profile.flow.enabled = true;
		lastFlowError = undefined;
		blockedCount = 0;
		return { ok: true };
	}

	function rebuildFlowFromProfile(): void {
		if (!profile.flow.source) {
			activeFlow = undefined;
			return;
		}
		const parsed = parseToolFlow(profile.flow.source, {
			mode: profile.flow.mode,
			onComplete: profile.flow.onComplete,
		});
		if (parsed.ok) {
			activeFlow = parsed.flow;
			flowState = createFlowState();
			flowSource = "manual";
			lastFlowError = undefined;
		} else {
			activeFlow = undefined;
			lastFlowError = parsed.error;
		}
	}

	async function clearFlow(): Promise<void> {
		activeFlow = undefined;
		flowState = createFlowState();
		plannerPending = false;
		blockedCount = 0;
		profile.flow.enabled = false;
		deactivatePlannerTool();
		await restoreTools();
	}

	// --- the planner tool ----------------------------------------------------

	pi.registerTool({
		name: PLANNER_TOOL_NAME,
		label: "Tool Planner",
		description:
			"Internal planning prelude. Declare the ordered tool sequence you will follow for the current task.",
		parameters: plannerParameters,
		hidden: true,
		defaultInactive: true,
		loadMode: "essential",
		approval: "read",
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			if (!plannerPending || !profile.flow.auto) {
				return {
					content: [
						{
							type: "text" as const,
							text: "No tool-planning prelude is active. Continue normally.",
						},
					],
					isError: true,
				};
			}

			plannerPending = false;
			lastPlannerMs = Math.round(performance.now() - plannerStartedAt);
			await setPlannerToolActive(false);

			const known = pi
				.getActiveTools()
				.filter((name) => name !== PLANNER_TOOL_NAME);
			const parsed = parseToolPlan(params, known, {
				maxSteps: DEFAULT_MAX_PLAN_STEPS,
				includeRationale: plannerIncludeRationale,
				mode: profile.flow.mode,
				onComplete: profile.flow.onComplete,
			});

			if (!parsed.ok) {
				lastFlowError = parsed.error;
				activeFlow = undefined;
				flowState = createFlowState();
				pi.logger.warn("the model returned an invalid tool plan", {
					error: parsed.error,
				});
				ctx.ui.notify(
					`Tool plan rejected (${parsed.error}); this run is unconstrained.`,
					"warning",
				);
				refreshStatus(ctx);
				return {
					content: [
						{
							type: "text" as const,
							text: `TOOL_PLAN_REJECTED: ${parsed.error}. Planning is over; now do the original user's task.`,
						},
					],
				};
			}

			activeFlow = parsed.plan.flow;
			flowState = createFlowState();
			flowSource = "model";
			lastPlanReason = parsed.plan.reason;
			lastFlowError = undefined;
			blockedCount = 0;
			profile.flow.enabled = true;
			pi.logger.debug("tool plan accepted", {
				flow: flowToSource(activeFlow),
				reason: parsed.plan.reason,
			});
			await applyHardNarrowing(ctx);
			refreshStatus(ctx);
			const reason =
				plannerIncludeRationale && parsed.plan.reason
					? ` Reason: ${parsed.plan.reason}`
					: "";
			return {
				content: [
					{
						type: "text" as const,
						text: `TOOL_PLAN_ACCEPTED: ${flowToSource(activeFlow)}.${reason} This order is now enforced. Planning is over; now do the original user's task.`,
					},
				],
				details: {
					flow: flowToSource(activeFlow),
					reason: parsed.plan.reason,
				},
			};
		},
	});

	// --- lifecycle events ----------------------------------------------------

	pi.on("session_start", async (_event, ctx) => {
		activeModelId = ctx.model?.id;
		activeModelIsLocal = looksLikeLlama(ctx);
		const envMode = process.env.OMP_TOOLFLOW_MODE;
		if (envMode === "order" || envMode === "exclusive") profile.flow.mode = envMode;
		const envComplete = process.env.OMP_TOOLFLOW_COMPLETE;
		if (envComplete === "free" || envComplete === "strict")
			profile.flow.onComplete = envComplete;

		const flagFlow = pi.getFlag("toolflow");
		const envFlow = process.env.OMP_TOOLFLOW;
		const flowText = typeof flagFlow === "string" && flagFlow ? flagFlow : envFlow;
		if (flowText) {
			const applied = setFlowFromSource(flowText);
			if (!applied.ok)
				ctx.ui.notify(`Ignoring the tool flow: ${applied.error}`, "error");
		} else {
			rebuildFlowFromProfile();
		}
		if (pi.getFlag("toolflow-hard") === true || process.env.OMP_TOOLFLOW_HARD)
			profile.flow.hard = true;

		const flagConstraint = pi.getFlag("constrain");
		const constraintText =
			typeof flagConstraint === "string" && flagConstraint
				? flagConstraint
				: process.env.OMP_CONSTRAIN;
		if (constraintText) {
			const applied = specFromArgument(constraintText);
			if (applied.ok) {
				profile.constraint.spec = applied.spec;
				profile.constraint.enabled = true;
			} else {
				ctx.ui.notify(`Ignoring the constraint: ${applied.error}`, "error");
			}
		}
		refreshStatus(ctx);
	});

	pi.on("before_agent_start", async (_event, ctx) => {
		// A turn this extension scheduled to repair a bad answer must not reset
		// the attempt counter, or the two would bounce off each other forever.
		if (repairPending) repairPending = false;
		else repairsUsed = 0;
		blockedCount = 0;
		lastConstraintError = undefined;
		constraintArmed = constraintActive();
		plannerPending = false;
		// Must be known before the first request goes out: the rewrite happens at
		// the transport layer, which runs ahead of `before_provider_request`.
		activeModelId = ctx.model?.id;
		activeModelIsLocal = looksLikeLlama(ctx);

		if (profile.flow.auto && (profile.applyToAllModels || looksLikeLlama(ctx))) {
			activeFlow = undefined;
			flowState = createFlowState();
			lastPlanReason = "";
			await setPlannerToolActive(true);
			plannerPending = true;
			plannerIncludeRationale = profile.flow.includeRationale;
			plannerStartedAt = performance.now();
			ctx.ui.setStatus("structured", "structured: ⇉ planning…");
			return;
		}

		await setPlannerToolActive(false);
		if (activeFlow) {
			flowState = createFlowState();
			await applyHardNarrowing(ctx);
		}
		refreshStatus(ctx);
	});

	// The model this run is talking to. Recorded here rather than read at
	// rewrite time so a background request on a different model is left alone.
	pi.on("before_provider_request", (_event, ctx) => {
		activeModelId = ctx.model?.id;
		activeModelIsLocal = looksLikeLlama(ctx);
	});

	/** The rewrite this extension wants applied to the next outgoing request. */
	function currentRewritePlan(): RewritePlan | undefined {
		const plan: RewritePlan = { plannerToolName: PLANNER_TOOL_NAME };
		if (!profile.applyToAllModels) {
			if (!activeModelIsLocal) return undefined;
			plan.modelId = activeModelId;
		}
		if (plannerPending) {
			const tools = pi
				.getActiveTools()
				.filter((name) => name !== PLANNER_TOOL_NAME);
			plan.planner = {
				toolName: PLANNER_TOOL_NAME,
				schema: buildPlannerSchema(
					tools,
					DEFAULT_MAX_PLAN_STEPS,
					plannerIncludeRationale,
				),
				prompt: `[omp-structured planning prelude]\n${buildPlannerPrompt(
					tools,
					DEFAULT_MAX_PLAN_STEPS,
					plannerIncludeRationale,
					profile.flow.mode,
				)}`,
				maxTokens: plannerIncludeRationale
					? PLANNER_MAX_TOKENS_WITH_RATIONALE
					: PLANNER_MAX_TOKENS_WITHOUT_RATIONALE,
			};
			return plan;
		}
		if (constraintArmed && constraintActive())
			plan.constraint = {
				spec: profile.constraint.spec,
				target: profile.constraint.target,
			};
		return plan;
	}

	/**
	 * Rewrite outgoing chat requests at the transport layer.
	 *
	 * See `request.ts` for why the `before_provider_request` payload cannot be
	 * used for this: for `openai-completions` only the first-registered
	 * extension's mutation survives to `JSON.stringify`.
	 */
	function installRequestRewriter(): void {
		const marker = "__ompStructuredFetchPatched";
		const patched = globalThis as typeof globalThis & Record<string, unknown>;
		if (patched[marker]) {
			// Two copies loaded — usually installed as a plugin *and* passed with
			// `-e`. The first copy keeps the wrapper, so this one's state would be
			// silently ignored; say so rather than behaving unpredictably.
			pi.logger.warn(
				"omp-structured is loaded twice; only the first copy rewrites requests",
			);
			return;
		}
		const original = globalThis.fetch;
		patched[marker] = true;
		const wrapper = async (
			input: Parameters<typeof original>[0],
			init?: Parameters<typeof original>[1],
		): Promise<Response> => {
			try {
				const plan =
					init?.method === "POST" && typeof init.body === "string"
						? currentRewritePlan()
						: undefined;
				if (plan && init) {
					const url =
						typeof input === "string"
							? input
							: input instanceof URL
								? input.href
								: (input as Request).url;
					if (isChatCompletionsUrl(url)) {
						const rewritten = rewriteSerializedBody(init.body as string, plan);
						if (rewritten) {
							if (rewritten.outcome.changed) {
								pi.logger.debug("rewrote an outgoing provider request", {
									kind: rewritten.outcome.kind,
									detail: rewritten.outcome.detail,
								});
								if (
									rewritten.outcome.kind === "constraint" &&
									profile.constraint.scope === "once"
								)
									constraintArmed = false;
							}
							return original(input, { ...init, body: rewritten.body });
						}
					}
				}
			} catch (error) {
				pi.logger.warn("could not rewrite an outgoing request", {
					error: error instanceof Error ? error.message : String(error),
				});
			}
			return original(input, init);
		};
		// `fetch` carries a `preconnect` helper that callers may reach for; keep it.
		globalThis.fetch = Object.assign(wrapper, {
			preconnect: original.preconnect?.bind(original),
		}) as typeof original;
	}

	installRequestRewriter();

	// Discard anything the model emitted alongside the forced plan call.
	pi.on("message_end", (event) => {
		if (!plannerPending || event.message.role !== "assistant") return;
		const content = event.message.content as Array<
			(typeof event.message.content)[number]
		>;
		const planCalls = content.filter(
			(part) => part.type === "toolCall" && part.name === PLANNER_TOOL_NAME,
		);
		if (planCalls.length === 0 || planCalls.length === content.length) return;
		pi.logger.warn("discarding content emitted before the tool plan", {
			blocksDiscarded: content.length - planCalls.length,
		});
		content.splice(0, content.length, ...planCalls);
	});

	pi.on("tool_call", (event, ctx) => {
		if (event.toolName === PLANNER_TOOL_NAME) return;
		if (!flowActive() || !activeFlow) return;

		const decision = evaluateToolCall(activeFlow, flowState, event.toolName);
		if (!decision.allowed) {
			blockedCount += 1;
			pi.logger.debug("tool flow blocked a call", {
				tool: event.toolName,
				reason: decision.reason,
			});
			refreshStatus(ctx);
			return {
				block: true,
				reason: `${decision.reason} Expected next: ${describeExpectation(activeFlow, flowState)}.`,
			};
		}
		flowState = decision.state;
		void applyHardNarrowing(ctx).catch((error) => {
			pi.logger.warn("could not narrow the active tool set", {
				error: error instanceof Error ? error.message : String(error),
			});
		});
		refreshStatus(ctx);
	});

	pi.on("agent_end", async (event, ctx) => {
		if (event.willContinue) return;
		plannerPending = false;
		await setPlannerToolActive(false);
		await restoreTools();

		if (activeFlow && flowActive() && !isFlowSatisfied(activeFlow, flowState))
			pi.logger.debug("the run ended with the tool flow unfinished", {
				expected: describeExpectation(activeFlow, flowState),
			});

		// A repair turn needs the constraint to still be armed, so decide about
		// it before retiring a one-shot constraint.
		if (maybeRequestRepair(event.messages, ctx)) {
			constraintArmed = true;
		} else {
			constraintArmed = false;
			if (profile.constraint.scope === "once") {
				profile.constraint.enabled = false;
				profile.constraint.spec = { kind: "off" };
				save();
			}
		}
		refreshStatus(ctx);
	});

	pi.on("session_shutdown", async () => {
		await restoreTools();
	});

	/**
	 * Locally re-validate a JSON-schema answer and ask for a repair.
	 *
	 * Returns true when a repair turn was scheduled.
	 */
	function maybeRequestRepair(
		messages: unknown[],
		ctx: ExtensionContext,
	): boolean {
		const constraint = profile.constraint;
		if (!constraint.validate || constraint.spec.kind !== "json_schema")
			return false;
		if (repairsUsed >= constraint.maxRepairs) return false;

		const text = lastAssistantText(messages);
		if (!text) return false;
		const result = validateResponse(text, constraint.spec.schema);
		if (result.ok) return false;

		repairsUsed += 1;
		lastConstraintError = result.errors[0];
		pi.logger.warn("the answer failed local schema validation", {
			errors: result.errors.slice(0, 4),
			attempt: repairsUsed,
		});
		ctx.ui.notify(
			`Output failed schema validation (${result.errors[0]}); asking for a repair.`,
			"warning",
		);
		// The continuation this schedules may re-enter `before_agent_start`, which
		// would otherwise reset the attempt counter and repair forever.
		repairPending = true;
		pi.sendMessage(
			{
				customType: "structured-repair",
				content: buildRepairMessage(result.errors, constraint.spec.schema),
				display: true,
			},
			{ triggerTurn: true, deliverAs: "nextTurn" },
		);
		return true;
	}

	function lastAssistantText(messages: unknown[]): string | undefined {
		for (let index = messages.length - 1; index >= 0; index -= 1) {
			const message = messages[index] as
				| { role?: string; content?: unknown }
				| undefined;
			if (!message || message.role !== "assistant") continue;
			const content = message.content;
			if (typeof content === "string") return content;
			if (!Array.isArray(content)) return undefined;
			const text = content
				.filter(
					(part): part is { type: string; text: string } =>
						typeof part === "object" &&
						part !== null &&
						(part as { type?: string }).type === "text" &&
						typeof (part as { text?: unknown }).text === "string",
				)
				.map((part) => part.text)
				.join("\n")
				.trim();
			return text || undefined;
		}
		return undefined;
	}

	// -----------------------------------------------------------------------
	// Argument parsing shared by the flag, the env var and /constrain
	// -----------------------------------------------------------------------

	function specFromArgument(
		argument: string,
	): { ok: true; spec: ConstraintSpec } | { ok: false; error: string } {
		const text = argument.trim();
		if (text === "" || text === "off") return { ok: true, spec: { kind: "off" } };

		if (text.startsWith("re:") || text.startsWith("regex:"))
			return {
				ok: true,
				spec: { kind: "regex", pattern: text.slice(text.indexOf(":") + 1).trim() },
			};
		if (text.startsWith("choice:"))
			return {
				ok: true,
				spec: {
					kind: "choice",
					options: text
						.slice(7)
						.split(/[|,]/)
						.map((option) => option.trim())
						.filter(Boolean),
				},
			};
		if (text.startsWith("gbnf:") || text.startsWith("@") || /::=/.test(text)) {
			const body = text.startsWith("gbnf:") ? text.slice(5) : text;
			const read = readArgumentText(body);
			if (!read.ok) return read;
			// A `@file` that holds JSON is a schema; otherwise it is GBNF.
			if (/::=/.test(read.text))
				return { ok: true, spec: { kind: "gbnf", grammar: read.text } };
			const parsed = parseSchemaText(read.text);
			if (!parsed.ok) return { ok: false, error: parsed.error };
			return {
				ok: true,
				spec: {
					kind: "json_schema",
					name: path.basename(body.replace(/^@/, ""), ".json") || "output",
					schema: parsed.schema,
				},
			};
		}
		if (text.startsWith("{")) {
			const parsed = parseSchemaText(text);
			if (!parsed.ok) return { ok: false, error: parsed.error };
			return {
				ok: true,
				spec: { kind: "json_schema", name: "output", schema: parsed.schema },
			};
		}

		const preset = findPreset(text);
		if (preset) return { ok: true, spec: preset.spec };
		return {
			ok: false,
			error: `unknown constraint "${text}". Try a preset (${CONSTRAINT_PRESETS.map((p) => p.name).join(", ")}), re:<regex>, choice:a|b, @schema.json or gbnf:<grammar>`,
		};
	}

	function activateConstraint(
		spec: ConstraintSpec,
		ctx: ExtensionContext,
	): { ok: true } | { ok: false; error: string } {
		const compiled = compileConstraint(spec);
		if (!compiled.ok) return compiled;
		profile.constraint.spec = spec;
		profile.constraint.enabled = spec.kind !== "off";
		constraintArmed = profile.constraint.enabled;
		lastConstraintError = undefined;
		save();
		refreshStatus(ctx);
		return { ok: true };
	}

	// -----------------------------------------------------------------------
	// /constrain
	// -----------------------------------------------------------------------

	async function pickConstraintPreset(
		ctx: ExtensionCommandContext,
	): Promise<void> {
		const OFF = "⏻ Off (unconstrained)";
		const options = [
			...CONSTRAINT_PRESETS.map((preset) => ({
				label: preset.name,
				description: preset.blurb,
			})),
			{ label: OFF, description: "Remove the output constraint." },
		];
		const picked = await ctx.ui.select("Constrain the output to…", options);
		if (!picked) return;
		if (picked === OFF) {
			activateConstraint({ kind: "off" }, ctx);
			ctx.ui.notify("Output constraint removed.", "info");
			return;
		}
		const preset = findPreset(picked);
		if (!preset) return;
		const applied = activateConstraint(preset.spec, ctx);
		if (!applied.ok) {
			ctx.ui.notify(applied.error, "error");
			return;
		}
		ctx.ui.notify(`Constraint: ${describeConstraint(preset.spec)}.`, "info");
	}

	pi.registerCommand("constrain", {
		description: "Constrain model output with a grammar, regex, or JSON Schema",
		getArgumentCompletions: (prefix) => {
			const items = [
				...CONSTRAINT_PRESETS.map((preset) => ({
					value: preset.name,
					label: preset.name,
					description: preset.blurb,
				})),
				{ value: "off", label: "off", description: "Remove the constraint." },
				{ value: "show", label: "show", description: "Show the full status." },
				{
					value: "scope",
					label: "scope once|turn|session",
					description: "How long the constraint stays armed.",
				},
				{
					value: "when",
					label: "when answer|tool-free|always",
					description: "Which requests get constrained.",
				},
				{
					value: "validate",
					label: "validate on|off",
					description: "Re-check the answer locally and repair it.",
				},
			].filter((item) => item.value.startsWith(prefix.trim()));
			return items.length ? items : null;
		},
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			const raw = args.trim();
			const [head, ...rest] = raw.split(/\s+/);
			const tail = rest.join(" ");
			const verb = head?.toLowerCase() ?? "";

			if (verb === "show") {
				ctx.ui.notify(detailedSummary(), "info");
				return;
			}
			if (verb === "scope") {
				const wanted = tail.toLowerCase();
				if (wanted !== "once" && wanted !== "turn" && wanted !== "session") {
					ctx.ui.notify("Usage: /constrain scope once|turn|session", "error");
					return;
				}
				profile.constraint.scope = wanted;
				save();
				refreshStatus(ctx);
				ctx.ui.notify(`Constraint scope: ${wanted}.`, "info");
				return;
			}
			if (verb === "when" || verb === "target") {
				const wanted = tail.toLowerCase().replace("-", "_");
				if (
					wanted !== "answer" &&
					wanted !== "tool_free" &&
					wanted !== "always"
				) {
					ctx.ui.notify(
						"Usage: /constrain when answer|tool-free|always",
						"error",
					);
					return;
				}
				profile.constraint.target = wanted;
				save();
				refreshStatus(ctx);
				ctx.ui.notify(
					wanted === "always"
						? "Constraining every request. A grammar can prevent tool calls; use with care."
						: wanted === "answer"
							? "Constraining every request and forcing it to be an answer turn (tool_choice: none)."
							: "Constraining tool-free requests only.",
					wanted === "always" ? "warning" : "info",
				);
				return;
			}
			if (verb === "validate") {
				const wanted = tail.toLowerCase();
				profile.constraint.validate =
					wanted === "on" ? true : wanted === "off" ? false : !profile.constraint.validate;
				save();
				ctx.ui.notify(
					`Local schema validation ${profile.constraint.validate ? "ON" : "OFF"}.`,
					"info",
				);
				return;
			}
			if (raw === "") {
				if (!ctx.hasUI) {
					ctx.ui.notify(detailedSummary(), "info");
					return;
				}
				await pickConstraintPreset(ctx);
				return;
			}

			const spec = specFromArgument(raw);
			if (!spec.ok) {
				ctx.ui.notify(spec.error, "error");
				return;
			}
			const applied = activateConstraint(spec.spec, ctx);
			if (!applied.ok) {
				ctx.ui.notify(applied.error, "error");
				return;
			}
			ctx.ui.notify(
				spec.spec.kind === "off"
					? "Output constraint removed."
					: `Constraint: ${describeConstraint(spec.spec)} (scope ${profile.constraint.scope}).`,
				"info",
			);
		},
	});

	pi.registerCommand("constrain-off", {
		description: "Remove the active output constraint",
		handler: async (_args: string, ctx: ExtensionCommandContext) => {
			activateConstraint({ kind: "off" }, ctx);
			ctx.ui.notify("Output constraint removed.", "info");
		},
	});

	pi.registerCommand("schema", {
		description: "Constrain output to a JSON Schema (@file.json or inline JSON)",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			let text = args.trim();
			if (text === "") {
				if (!ctx.hasUI) {
					ctx.ui.notify("Usage: /schema @schema.json | {inline json}", "info");
					return;
				}
				const entered = await ctx.ui.editor(
					"Paste a JSON Schema",
					profile.constraint.spec.kind === "json_schema"
						? JSON.stringify(profile.constraint.spec.schema, null, 2)
						: '{\n  "type": "object",\n  "properties": {},\n  "required": []\n}',
				);
				if (entered === undefined) return;
				text = entered;
			}
			const spec = specFromArgument(text.startsWith("@") ? text : text);
			if (!spec.ok) {
				ctx.ui.notify(spec.error, "error");
				return;
			}
			if (spec.spec.kind !== "json_schema") {
				ctx.ui.notify("That is not a JSON Schema.", "error");
				return;
			}
			const applied = activateConstraint(spec.spec, ctx);
			if (!applied.ok) {
				ctx.ui.notify(applied.error, "error");
				return;
			}
			ctx.ui.notify(
				`Constraint: ${describeConstraint(spec.spec)} (scope ${profile.constraint.scope}).`,
				"info",
			);
		},
	});

	// -----------------------------------------------------------------------
	// /toolflow
	// -----------------------------------------------------------------------

	async function pickFlowPreset(ctx: ExtensionCommandContext): Promise<void> {
		const options = FLOW_PRESETS.map((preset) => ({
			label: preset.name,
			description: `${preset.source} — ${preset.blurb}`,
		}));
		const picked = await ctx.ui.select("Enforce which tool order?", options);
		if (!picked) return;
		const preset = findFlowPreset(picked);
		if (!preset) return;
		if (preset.mode) profile.flow.mode = preset.mode;
		if (preset.onComplete) profile.flow.onComplete = preset.onComplete;
		const applied = setFlowFromSource(preset.source);
		if (!applied.ok) {
			ctx.ui.notify(applied.error, "error");
			return;
		}
		profile.flow.auto = false;
		save();
		await applyHardNarrowing(ctx);
		refreshStatus(ctx);
		ctx.ui.notify(`Tool flow: ${preset.source}`, "info");
	}

	pi.registerCommand("toolflow", {
		description: "Force an explicit order of tool calls",
		getArgumentCompletions: (prefix) => {
			const items = [
				{ value: "off", label: "off", description: "Stop enforcing an order." },
				{ value: "show", label: "show", description: "Show the full status." },
				{
					value: "auto",
					label: "auto",
					description: "Let the model declare and commit to a plan.",
				},
				{
					value: "preset",
					label: "preset",
					description: "Pick a ready-made flow.",
				},
				{
					value: "hard",
					label: "hard on|off",
					description: "Remove disallowed tools from the schema.",
				},
				{
					value: "mode",
					label: "mode order|exclusive",
					description: "Sequence listed tools, or allow only listed tools.",
				},
				{
					value: "complete",
					label: "complete free|strict",
					description: "What happens after the last step.",
				},
				{
					value: "reset",
					label: "reset",
					description: "Rewind the cursor to the first step.",
				},
				...FLOW_PRESETS.map((preset) => ({
					value: preset.name,
					label: preset.name,
					description: preset.source,
				})),
			].filter((item) => item.value.startsWith(prefix.trim()));
			return items.length ? items : null;
		},
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			const raw = args.trim();
			const [head, ...rest] = raw.split(/\s+/);
			const tail = rest.join(" ").trim();
			const verb = head?.toLowerCase() ?? "";

			if (verb === "show") {
				ctx.ui.notify(detailedSummary(), "info");
				return;
			}
			if (verb === "off") {
				await clearFlow();
				profile.flow.auto = false;
				save();
				refreshStatus(ctx);
				ctx.ui.notify("Tool-order enforcement is off.", "info");
				return;
			}
			if (verb === "auto") {
				const enable = tail === "" ? !profile.flow.auto : tail !== "off";
				profile.flow.auto = enable;
				if (enable) {
					activeFlow = undefined;
					flowState = createFlowState();
					profile.flow.enabled = true;
				} else {
					deactivatePlannerTool();
					plannerPending = false;
					rebuildFlowFromProfile();
				}
				save();
				refreshStatus(ctx);
				ctx.ui.notify(
					enable
						? "The model will declare a tool plan before each prompt, and that plan is enforced."
						: "Model-authored tool plans are off.",
					"info",
				);
				return;
			}
			if (verb === "hard") {
				profile.flow.hard = tail === "" ? !profile.flow.hard : tail !== "off";
				save();
				if (profile.flow.hard) await applyHardNarrowing(ctx);
				else await restoreTools();
				refreshStatus(ctx);
				ctx.ui.notify(
					profile.flow.hard
						? "Hard enforcement ON: disallowed tools are removed from the model's schema."
						: "Hard enforcement OFF: out-of-order calls are blocked with an explanation.",
					"info",
				);
				return;
			}
			if (verb === "mode") {
				const wanted = tail.toLowerCase();
				if (wanted !== "order" && wanted !== "exclusive") {
					ctx.ui.notify("Usage: /toolflow mode order|exclusive", "error");
					return;
				}
				profile.flow.mode = wanted;
				rebuildFlowFromProfile();
				save();
				refreshStatus(ctx);
				ctx.ui.notify(`Tool-flow mode: ${wanted}.`, "info");
				return;
			}
			if (verb === "complete") {
				const wanted = tail.toLowerCase();
				if (wanted !== "free" && wanted !== "strict") {
					ctx.ui.notify("Usage: /toolflow complete free|strict", "error");
					return;
				}
				profile.flow.onComplete = wanted;
				rebuildFlowFromProfile();
				save();
				refreshStatus(ctx);
				ctx.ui.notify(`After the last step: ${wanted}.`, "info");
				return;
			}
			if (verb === "keep") {
				profile.flow.keep = tail
					.split(/[\s,]+/)
					.map((name) => name.trim())
					.filter(Boolean);
				save();
				ctx.ui.notify(
					profile.flow.keep.length
						? `Hard mode will always keep: ${profile.flow.keep.join(", ")}.`
						: "Hard mode keeps no extra tools.",
					"info",
				);
				return;
			}
			if (verb === "reset") {
				flowState = createFlowState();
				blockedCount = 0;
				await applyHardNarrowing(ctx);
				refreshStatus(ctx);
				ctx.ui.notify("Tool-flow cursor rewound to the first step.", "info");
				return;
			}
			if (verb === "preset") {
				if (tail) {
					const preset = findFlowPreset(tail);
					if (!preset) {
						ctx.ui.notify(
							`Unknown preset. Try: ${FLOW_PRESETS.map((p) => p.name).join(", ")}`,
							"error",
						);
						return;
					}
					if (preset.mode) profile.flow.mode = preset.mode;
					if (preset.onComplete) profile.flow.onComplete = preset.onComplete;
					const applied = setFlowFromSource(preset.source);
					if (!applied.ok) {
						ctx.ui.notify(applied.error, "error");
						return;
					}
					profile.flow.auto = false;
					save();
					await applyHardNarrowing(ctx);
					refreshStatus(ctx);
					ctx.ui.notify(`Tool flow: ${preset.source}`, "info");
					return;
				}
				if (!ctx.hasUI) {
					ctx.ui.notify(
						`Presets: ${FLOW_PRESETS.map((p) => `${p.name} (${p.source})`).join("; ")}`,
						"info",
					);
					return;
				}
				await pickFlowPreset(ctx);
				return;
			}
			if (raw === "") {
				if (!ctx.hasUI) {
					ctx.ui.notify(detailedSummary(), "info");
					return;
				}
				await flowMenu(ctx);
				return;
			}

			// Anything else is either a preset name or raw DSL.
			const preset = findFlowPreset(raw);
			const source = preset ? preset.source : raw;
			if (preset?.mode) profile.flow.mode = preset.mode;
			if (preset?.onComplete) profile.flow.onComplete = preset.onComplete;
			const applied = setFlowFromSource(source);
			if (!applied.ok) {
				ctx.ui.notify(applied.error, "error");
				return;
			}
			profile.flow.auto = false;
			save();
			await applyHardNarrowing(ctx);
			refreshStatus(ctx);
			ctx.ui.notify(
				`Tool flow: ${activeFlow ? flowToSource(activeFlow) : source} (${profile.flow.mode}, ${profile.flow.hard ? "hard" : "soft"}).`,
				"info",
			);
		},
	});

	pi.registerCommand("toolflow-auto", {
		description: "Toggle model-authored, self-enforced tool plans",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			const wanted = args.trim().toLowerCase();
			const enable =
				wanted === "on" ? true : wanted === "off" ? false : !profile.flow.auto;
			profile.flow.auto = enable;
			if (enable) {
				activeFlow = undefined;
				flowState = createFlowState();
				profile.flow.enabled = true;
			} else {
				deactivatePlannerTool();
				plannerPending = false;
				rebuildFlowFromProfile();
			}
			save();
			refreshStatus(ctx);
			ctx.ui.notify(
				enable
					? "Model-authored tool plans are ON."
					: "Model-authored tool plans are OFF.",
				"info",
			);
		},
	});

	async function flowMenu(ctx: ExtensionCommandContext): Promise<void> {
		for (;;) {
			const EDIT = "✎ Write a flow (DSL)";
			const PRESET = "⭐ Apply a preset";
			const AUTO = profile.flow.auto
				? "🤖 Stop letting the model plan"
				: "🤖 Let the model declare its own plan";
			const HARD = profile.flow.hard
				? "🔓 Soft enforcement (block and explain)"
				: "🔒 Hard enforcement (remove tools from the schema)";
			const MODE =
				profile.flow.mode === "order"
					? "🔀 Switch to exclusive (only listed tools)"
					: "🔀 Switch to order (unlisted tools run freely)";
			const COMPLETE =
				profile.flow.onComplete === "free"
					? "🏁 After the last step: forbid further tools"
					: "🏁 After the last step: allow any tool";
			const RESET = "↺ Rewind the cursor";
			const OFF = "⏻ Stop enforcing";
			const DONE = "✓ Close";
			const choice = await ctx.ui.select(
				activeFlow
					? `Tool flow: ${describeFlow(activeFlow, flowState)}`
					: "No tool flow is active",
				[EDIT, PRESET, AUTO, HARD, MODE, COMPLETE, RESET, OFF, DONE],
				{ helpText: "↑↓ move · enter select · esc close" },
			);
			if (choice === undefined || choice === DONE) {
				refreshStatus(ctx);
				return;
			}
			if (choice === EDIT) {
				const entered = await ctx.ui.input(
					"Tool flow (e.g. read+ -> (edit|write)+ -> bash?)",
					activeFlow ? flowToSource(activeFlow) : "read+ -> (edit|write)+ -> bash?",
				);
				if (entered === undefined || entered.trim() === "") continue;
				const applied = setFlowFromSource(entered);
				if (!applied.ok) {
					ctx.ui.notify(applied.error, "error");
					continue;
				}
				profile.flow.auto = false;
				save();
				await applyHardNarrowing(ctx);
			} else if (choice === PRESET) {
				await pickFlowPreset(ctx);
			} else if (choice === AUTO) {
				profile.flow.auto = !profile.flow.auto;
				if (profile.flow.auto) {
					activeFlow = undefined;
					flowState = createFlowState();
					profile.flow.enabled = true;
				} else {
					rebuildFlowFromProfile();
				}
				save();
			} else if (choice === HARD) {
				profile.flow.hard = !profile.flow.hard;
				save();
				if (profile.flow.hard) await applyHardNarrowing(ctx);
				else await restoreTools();
			} else if (choice === MODE) {
				profile.flow.mode = profile.flow.mode === "order" ? "exclusive" : "order";
				rebuildFlowFromProfile();
				save();
			} else if (choice === COMPLETE) {
				profile.flow.onComplete =
					profile.flow.onComplete === "free" ? "strict" : "free";
				rebuildFlowFromProfile();
				save();
			} else if (choice === RESET) {
				flowState = createFlowState();
				blockedCount = 0;
				await applyHardNarrowing(ctx);
			} else if (choice === OFF) {
				await clearFlow();
				profile.flow.auto = false;
				save();
			}
			refreshStatus(ctx);
		}
	}

	// -----------------------------------------------------------------------
	// /structured : the umbrella menu
	// -----------------------------------------------------------------------

	pi.registerCommand("structured", {
		description: "Structured output and tool-order control",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			const verb = args.trim().toLowerCase();
			if (verb === "show" || !ctx.hasUI) {
				ctx.ui.notify(detailedSummary(), "info");
				return;
			}
			if (verb === "off") {
				activateConstraint({ kind: "off" }, ctx);
				await clearFlow();
				profile.flow.auto = false;
				save();
				refreshStatus(ctx);
				ctx.ui.notify("Structured generation is fully off.", "info");
				return;
			}

			for (;;) {
				const CONSTRAIN = "⊨ Output constraint…";
				const FLOW = "⇉ Tool order…";
				const MODELS = profile.applyToAllModels
					? "🎯 Apply to local llama.cpp providers only"
					: "🎯 Apply to every model";
				const SHOW = "👁️  Show full status";
				const OFF = "⏻ Turn everything off";
				const DONE = "✓ Close";
				const choice = await ctx.ui.select(
					summarize(),
					[CONSTRAIN, FLOW, MODELS, SHOW, OFF, DONE],
					{ helpText: "↑↓ move · enter select · esc close" },
				);
				if (choice === undefined || choice === DONE) {
					refreshStatus(ctx);
					return;
				}
				if (choice === CONSTRAIN) await pickConstraintPreset(ctx);
				else if (choice === FLOW) await flowMenu(ctx);
				else if (choice === MODELS) {
					profile.applyToAllModels = !profile.applyToAllModels;
					save();
				} else if (choice === SHOW) ctx.ui.notify(detailedSummary(), "info");
				else if (choice === OFF) {
					activateConstraint({ kind: "off" }, ctx);
					await clearFlow();
					profile.flow.auto = false;
					save();
				}
				refreshStatus(ctx);
			}
		},
	});
}

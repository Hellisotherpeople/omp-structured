/**
 * Outgoing-request rewriting.
 *
 * omp exposes `before_provider_request`, and for most providers returning a new
 * payload from it works. The `openai-completions` provider — the one a local
 * llama.cpp server uses — calls the hook without awaiting it and ignores its
 * return value:
 *
 *     options?.onPayload?.(params, model);
 *     ...
 *     await postOpenAIStream({ ..., body: params });   // JSON.stringify(params)
 *
 * The extension runner awaits each handler in turn, so only the handler that
 * runs before the runner's first `await` mutates `params` in time. Whichever
 * extension happens to be registered first wins and every later one silently
 * loses its edit — including this one whenever, say, omp-samplers is also
 * installed. Verified against omp 17.0.7: identical runs land the grammar with
 * this extension loaded first and drop it when loaded second.
 *
 * So the rewrite happens on the serialized body instead, which is
 * order-independent and composes on top of whatever other extensions did to the
 * payload object. Everything here is pure; `index.ts` owns the transport hook.
 */
import {
	clearConstraint,
	type ConstraintSpec,
	type ConstraintTarget,
	constrainRequest,
} from "./constraints";
import { preparePlannerRequest, removePlannerTool } from "./toolflow";

export interface PlannerRewrite {
	toolName: string;
	schema: Record<string, unknown>;
	prompt: string;
	maxTokens: number;
}

export interface ConstraintRewrite {
	spec: ConstraintSpec;
	target: ConstraintTarget;
}

export interface RewritePlan {
	/** Always set, so the internal planning tool can be stripped from answers. */
	plannerToolName: string;
	/** Present only while the planning prelude is running. */
	planner?: PlannerRewrite;
	/** Present only while a constraint is armed. */
	constraint?: ConstraintRewrite;
	/** When set, only rewrite bodies addressed to this exact model id. */
	modelId?: string;
}

export type RewriteOutcome =
	| { changed: false; reason: string }
	| { changed: true; kind: "planner" | "constraint" | "strip"; detail?: string };

/** Chat-completions endpoints, with or without a `/v1` prefix. */
export function isChatCompletionsUrl(url: string): boolean {
	try {
		const { pathname } = new URL(url);
		return pathname.endsWith("/chat/completions");
	} catch {
		return false;
	}
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** True for something that looks like an OpenAI chat-completions body. */
export function looksLikeChatBody(
	value: unknown,
): value is Record<string, unknown> {
	return (
		isRecord(value) && Array.isArray(value.messages) && typeof value.model === "string"
	);
}

function toolCount(body: Record<string, unknown>): number {
	return Array.isArray(body.tools) ? body.tools.length : 0;
}

/**
 * Apply a plan to a parsed request body, in place.
 *
 * Ordering matters: the planning prelude replaces the whole request, so it wins
 * outright; otherwise the internal planning tool is stripped before a
 * constraint is considered, so the constraint sees the real tool list.
 */
export function rewriteChatRequest(
	body: Record<string, unknown>,
	plan: RewritePlan,
): RewriteOutcome {
	if (plan.modelId !== undefined && body.model !== plan.modelId)
		return { changed: false, reason: `body targets ${String(body.model)}` };

	if (plan.planner) {
		preparePlannerRequest(
			body,
			plan.planner.toolName,
			plan.planner.schema,
			plan.planner.maxTokens,
			plan.planner.prompt,
		);
		return { changed: true, kind: "planner" };
	}

	const before = toolCount(body);
	removePlannerTool(body, plan.plannerToolName);
	const stripped = toolCount(body) !== before;

	if (!plan.constraint) {
		return stripped
			? { changed: true, kind: "strip" }
			: { changed: false, reason: "nothing armed" };
	}

	const applied = constrainRequest(
		body,
		plan.constraint.spec,
		plan.constraint.target,
	);
	if (applied.skipped)
		return stripped
			? { changed: true, kind: "strip" }
			: { changed: false, reason: "request is not a constraint target" };
	if (!applied.ok) {
		clearConstraint(body);
		return stripped
			? { changed: true, kind: "strip", detail: applied.error }
			: { changed: false, reason: applied.error };
	}
	return {
		changed: true,
		kind: "constraint",
		detail: Object.keys(applied.fields).join(","),
	};
}

/**
 * Rewrite a serialized request body.
 *
 * Returns the replacement JSON string, or undefined when the body is not a chat
 * request, is addressed elsewhere, or needs no change.
 */
export function rewriteSerializedBody(
	serialized: string,
	plan: RewritePlan,
): { body: string; outcome: RewriteOutcome } | undefined {
	let parsed: unknown;
	try {
		parsed = JSON.parse(serialized);
	} catch {
		return undefined;
	}
	if (!looksLikeChatBody(parsed)) return undefined;
	const outcome = rewriteChatRequest(parsed, plan);
	if (!outcome.changed) return undefined;
	return { body: JSON.stringify(parsed), outcome };
}

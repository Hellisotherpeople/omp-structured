import { describe, expect, test } from "bun:test";
import { JSON_VALUE_GBNF } from "./constraints";
import {
	isChatCompletionsUrl,
	looksLikeChatBody,
	type RewritePlan,
	rewriteChatRequest,
	rewriteSerializedBody,
} from "./request";

const PLANNER = "declare_tool_plan";

function chatBody(extra: Record<string, unknown> = {}): Record<string, unknown> {
	return {
		model: "mock-model",
		messages: [{ role: "user", content: "hi" }],
		...extra,
	};
}

describe("isChatCompletionsUrl", () => {
	test("matches chat-completions endpoints with or without /v1", () => {
		expect(isChatCompletionsUrl("http://127.0.0.1:8080/v1/chat/completions")).toBe(
			true,
		);
		expect(isChatCompletionsUrl("http://127.0.0.1:8080/chat/completions")).toBe(true);
		expect(
			isChatCompletionsUrl("http://127.0.0.1:8080/v1/chat/completions?x=1"),
		).toBe(true);
	});

	test("rejects everything else", () => {
		expect(isChatCompletionsUrl("http://127.0.0.1:8080/v1/models")).toBe(false);
		expect(isChatCompletionsUrl("http://127.0.0.1:8080/completions")).toBe(false);
		expect(isChatCompletionsUrl("not a url")).toBe(false);
	});
});

describe("looksLikeChatBody", () => {
	test("requires messages and a model", () => {
		expect(looksLikeChatBody({ model: "m", messages: [] })).toBe(true);
		expect(looksLikeChatBody({ messages: [] })).toBe(false);
		expect(looksLikeChatBody({ model: "m" })).toBe(false);
		expect(looksLikeChatBody("{}")).toBe(false);
		expect(looksLikeChatBody(null)).toBe(false);
	});
});

describe("rewriteChatRequest", () => {
	test("leaves a body addressed to another model alone", () => {
		const body = chatBody();
		const plan: RewritePlan = {
			plannerToolName: PLANNER,
			modelId: "other",
			constraint: { spec: { kind: "json" }, target: "always" },
		};
		const outcome = rewriteChatRequest(body, plan);
		expect(outcome.changed).toBe(false);
		expect(body.grammar).toBeUndefined();
	});

	test("the planning prelude replaces the request", () => {
		const body = chatBody({
			tools: [{ type: "function", function: { name: "read" } }],
			max_completion_tokens: 4096,
		});
		const outcome = rewriteChatRequest(body, {
			plannerToolName: PLANNER,
			planner: {
				toolName: PLANNER,
				schema: { type: "object" },
				prompt: "plan",
				maxTokens: 256,
			},
			// A constraint must not be applied to the planning turn.
			constraint: { spec: { kind: "json" }, target: "always" },
		});
		expect(outcome).toMatchObject({ changed: true, kind: "planner" });
		expect(body.tool_choice).toBe("required");
		expect(body.grammar).toBeUndefined();
		expect((body.tools as Array<{ function: { name: string } }>)[0].function.name).toBe(
			PLANNER,
		);
	});

	test("strips the planning tool from an ordinary request", () => {
		const body = chatBody({
			tools: [
				{ type: "function", function: { name: PLANNER } },
				{ type: "function", function: { name: "read" } },
			],
		});
		const outcome = rewriteChatRequest(body, { plannerToolName: PLANNER });
		expect(outcome).toMatchObject({ changed: true, kind: "strip" });
		expect(body.tools).toHaveLength(1);
	});

	test("reports no change when there is nothing to do", () => {
		const body = chatBody({ tools: [{ type: "function", function: { name: "read" } }] });
		expect(rewriteChatRequest(body, { plannerToolName: PLANNER }).changed).toBe(false);
	});

	test("applies an armed constraint", () => {
		const body = chatBody();
		const outcome = rewriteChatRequest(body, {
			plannerToolName: PLANNER,
			constraint: { spec: { kind: "json" }, target: "answer" },
		});
		expect(outcome).toMatchObject({ changed: true, kind: "constraint" });
		expect(body.grammar).toBe(JSON_VALUE_GBNF);
	});

	test("respects a target that skips this request", () => {
		const body = chatBody({ tools: [{ type: "function", function: { name: "read" } }] });
		const outcome = rewriteChatRequest(body, {
			plannerToolName: PLANNER,
			constraint: { spec: { kind: "json" }, target: "tool_free" },
		});
		expect(outcome.changed).toBe(false);
		expect(body.grammar).toBeUndefined();
	});

	test("a constraint that will not compile leaves the body clean", () => {
		const body = chatBody();
		const outcome = rewriteChatRequest(body, {
			plannerToolName: PLANNER,
			constraint: { spec: { kind: "regex", pattern: "(?=x)" }, target: "answer" },
		});
		expect(outcome.changed).toBe(false);
		expect(body.grammar).toBeUndefined();
	});

	test("strips the planning tool even when the constraint is skipped", () => {
		const body = chatBody({
			tools: [
				{ type: "function", function: { name: PLANNER } },
				{ type: "function", function: { name: "read" } },
			],
		});
		const outcome = rewriteChatRequest(body, {
			plannerToolName: PLANNER,
			constraint: { spec: { kind: "json" }, target: "tool_free" },
		});
		expect(outcome).toMatchObject({ changed: true, kind: "strip" });
		expect(body.tools).toHaveLength(1);
	});
});

describe("rewriteSerializedBody", () => {
	test("round-trips a changed body", () => {
		const result = rewriteSerializedBody(JSON.stringify(chatBody()), {
			plannerToolName: PLANNER,
			constraint: { spec: { kind: "choice", options: ["a", "b"] }, target: "answer" },
		});
		expect(result).toBeDefined();
		expect(JSON.parse(result?.body ?? "{}").grammar).toBe('root ::= "a" | "b"');
	});

	test("returns undefined for unrelated or unparseable bodies", () => {
		expect(rewriteSerializedBody("not json", { plannerToolName: PLANNER })).toBeUndefined();
		expect(
			rewriteSerializedBody(JSON.stringify({ hello: "world" }), {
				plannerToolName: PLANNER,
				constraint: { spec: { kind: "json" }, target: "always" },
			}),
		).toBeUndefined();
		expect(
			rewriteSerializedBody(JSON.stringify(chatBody()), { plannerToolName: PLANNER }),
		).toBeUndefined();
	});
});

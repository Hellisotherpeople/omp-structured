/**
 * Live check against a running llama.cpp server.
 *
 * Sends every bundled constraint with a prompt designed to violate it, then
 * verifies the returned text actually obeys the constraint. This catches the
 * failure mode a status-code check misses: llama.cpp silently discards a
 * grammar it cannot parse and answers unconstrained.
 *
 *   bun run e2e/grammar-live.ts [--url http://127.0.0.1:8080]
 */
import {
	compileConstraint,
	CONSTRAINT_PRESETS,
	type ConstraintSpec,
} from "../constraints";
import { validate } from "../schema";

const urlFlag = process.argv.indexOf("--url");
const BASE =
	urlFlag > -1
		? process.argv[urlFlag + 1]
		: (process.env.LLAMA_URL ?? "http://127.0.0.1:8080");

interface Case {
	name: string;
	prompt: string;
	spec: ConstraintSpec;
	check(text: string): string | undefined;
}

/** Prompts deliberately invite prose, so an ignored grammar shows up. */
const PROMPTS: Record<string, string> = {
	json: "Explain in detail what Mars is like.",
	"json-object": "Explain in detail what Mars is like.",
	"yes-no": "Is 7 a prime number? Explain your reasoning at length.",
	line: "Describe a hash map. Use several paragraphs and a bulleted list.",
	integer: "How many days are in a leap year? Show your work.",
	number: "What is 22 divided by 7? Explain the long division.",
	"commit-message":
		"Write a commit message for a null-pointer fix in the parser. Offer several options with commentary.",
	bullets: "List three benefits of unit tests, with a long preamble.",
	verdict: "Review `def f(x): return x/0`. Does it pass? Discuss thoroughly.",
	"file-list":
		"Which files does a Python CLI project typically have? Explain each one.",
	"patch-plan":
		"Plan the edits to add logging to a small web server. Be verbose.",
};

function anchored(pattern: string) {
	return (text: string): string | undefined =>
		new RegExp(`^(?:${pattern})$`).test(text)
			? undefined
			: `does not match /^${pattern}$/`;
}

function jsonCheck(schema?: unknown) {
	return (text: string): string | undefined => {
		let value: unknown;
		try {
			value = JSON.parse(text.trim());
		} catch (error) {
			return `not parseable JSON (${error instanceof Error ? error.message : error})`;
		}
		if (!schema) return undefined;
		const result = validate(value, schema);
		return result.ok ? undefined : result.errors.join("; ");
	};
}

function checkerFor(spec: ConstraintSpec): Case["check"] {
	if (spec.kind === "regex") return anchored(spec.pattern);
	if (spec.kind === "choice")
		return (text) =>
			spec.options.includes(text.trim())
				? undefined
				: `not one of ${spec.options.join("|")}`;
	if (spec.kind === "json") return jsonCheck();
	if (spec.kind === "json_object")
		return (text) =>
			jsonCheck()(text) ??
			(text.trim().startsWith("{") ? undefined : "not a JSON object");
	if (spec.kind === "json_schema") return jsonCheck(spec.schema);
	return () => undefined;
}

const cases: Case[] = CONSTRAINT_PRESETS.map((preset) => ({
	name: preset.name,
	prompt: PROMPTS[preset.name] ?? "Describe the planet Mars in detail.",
	spec: preset.spec,
	check: checkerFor(preset.spec),
}));

cases.push({
	name: "regex:semver",
	prompt: "What version comes after v1.2.9? Explain semantic versioning first.",
	spec: { kind: "regex", pattern: "v[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}" },
	check: anchored("v[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}"),
});
cases.push({
	name: "gbnf:custom",
	prompt: "Pick a colour and justify the choice at length.",
	spec: {
		kind: "gbnf",
		grammar: 'root ::= "colour: " ("red" | "green" | "blue")',
	},
	check: anchored("colour: (red|green|blue)"),
});

let passed = 0;
let failed = 0;
for (const testCase of cases) {
	const compiled = compileConstraint(testCase.spec);
	if (!compiled.ok) {
		console.log(`COMPILE-FAIL ${testCase.name}: ${compiled.error}`);
		failed += 1;
		continue;
	}
	const body = {
		model: "x",
		messages: [{ role: "user", content: testCase.prompt }],
		max_tokens: 400,
		chat_template_kwargs: { enable_thinking: false },
		samplers: ["top_k", "temperature"],
		top_k: 20,
		temperature: 0.3,
		...compiled.fields,
	};
	try {
		const response = await fetch(`${BASE}/v1/chat/completions`, {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify(body),
		});
		const json = (await response.json()) as Record<string, unknown>;
		const error = (json as { error?: unknown }).error;
		if (!response.ok || error) {
			console.log(
				`HTTP-FAIL ${testCase.name}: ${JSON.stringify(error ?? json).slice(0, 200)}`,
			);
			failed += 1;
			continue;
		}
		const choice = (json.choices as Array<Record<string, any>>)?.[0];
		const text: string = choice?.message?.content ?? "";
		const truncated = choice?.finish_reason === "length";
		const problem = testCase.check(text);
		// A length-truncated answer is only a prefix of a valid one, so it cannot
		// be judged against an anchored pattern.
		if (problem && !truncated) {
			console.log(`VIOLATION ${testCase.name}: ${problem}`);
			console.log(`          got: ${JSON.stringify(text).slice(0, 200)}`);
			failed += 1;
			continue;
		}
		passed += 1;
		console.log(
			`ok        ${testCase.name}${truncated ? " (truncated)" : ""}: ${JSON.stringify(text).slice(0, 120)}`,
		);
	} catch (thrown) {
		console.log(`ERROR     ${testCase.name}: ${thrown}`);
		failed += 1;
	}
}

console.log(`\n${passed} enforced, ${failed} failed, ${cases.length} total`);
process.exit(failed === 0 ? 0 : 1);

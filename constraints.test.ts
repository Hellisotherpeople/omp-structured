import { describe, expect, test } from "bun:test";
import {
	applyConstraint,
	choiceToGbnf,
	clearConstraint,
	compileConstraint,
	constrainRequest,
	CONSTRAINT_PRESETS,
	describeConstraint,
	findPreset,
	gbnfString,
	JSON_OBJECT_GBNF,
	JSON_VALUE_GBNF,
	MAX_REPEAT_BOUND,
	regexToGbnf,
	requestIsToolFree,
	shouldConstrainRequest,
} from "./constraints";

function grammarOf(result: ReturnType<typeof regexToGbnf>): string {
	if (!result.ok) throw new Error(`expected success, got: ${result.error}`);
	return String(result.fields.grammar);
}

describe("gbnf string quoting", () => {
	test("escapes quotes, backslashes and control characters", () => {
		expect(gbnfString('a"b\\c')).toBe('"a\\"b\\\\c"');
		expect(gbnfString("line\nnext\ttab")).toBe('"line\\nnext\\ttab"');
		expect(gbnfString("\u0007")).toBe('"\\u0007"');
	});
});

describe("choice constraints", () => {
	test("emits one alternation of quoted literals", () => {
		const result = choiceToGbnf(["yes", "no"]);
		expect(result.ok).toBe(true);
		if (result.ok) expect(result.fields.grammar).toBe('root ::= "yes" | "no"');
	});

	test("trims, drops blanks and deduplicates", () => {
		const result = choiceToGbnf([" a ", "", "a", "b"]);
		expect(result.ok).toBe(true);
		if (result.ok) expect(result.fields.grammar).toBe('root ::= "a" | "b"');
	});

	test("rejects an empty option list", () => {
		expect(choiceToGbnf([]).ok).toBe(false);
		expect(choiceToGbnf(["  "]).ok).toBe(false);
	});
});

describe("regex to GBNF", () => {
	test("compiles literals and concatenation", () => {
		expect(grammarOf(regexToGbnf("abc"))).toBe('root ::= "a" "b" "c"');
	});

	test("ignores redundant anchors", () => {
		expect(grammarOf(regexToGbnf("^ab$"))).toBe('root ::= "a" "b"');
	});

	test("compiles alternation and groups", () => {
		expect(grammarOf(regexToGbnf("(cat|dog)"))).toBe(
			'root ::= "c" "a" "t" | "d" "o" "g"',
		);
		expect(grammarOf(regexToGbnf("x(a|b)y"))).toBe(
			'root ::= "x" ( "a" | "b" ) "y"',
		);
	});

	test("compiles character classes, including negation and shorthands", () => {
		expect(grammarOf(regexToGbnf("[a-z0-9_]"))).toBe("root ::= [a-z0-9_]");
		expect(grammarOf(regexToGbnf("[^\\n]"))).toBe("root ::= [^\\n]");
		expect(grammarOf(regexToGbnf("\\d"))).toBe("root ::= [0-9]");
		expect(grammarOf(regexToGbnf("\\w"))).toBe("root ::= [0-9A-Za-z_]");
		expect(grammarOf(regexToGbnf("\\S"))).toBe("root ::= [^ \\t\\n\\r]");
	});

	test("maps quantifiers onto native GBNF repetition", () => {
		expect(grammarOf(regexToGbnf("a*"))).toBe('root ::= "a"*');
		expect(grammarOf(regexToGbnf("a+"))).toBe('root ::= "a"+');
		expect(grammarOf(regexToGbnf("a?"))).toBe('root ::= "a"?');
		expect(grammarOf(regexToGbnf("a{3}"))).toBe('root ::= "a"{3}');
		expect(grammarOf(regexToGbnf("a{2,}"))).toBe('root ::= "a"{2,}');
		expect(grammarOf(regexToGbnf("a{2,5}"))).toBe('root ::= "a"{2,5}');
	});

	test("parenthesizes a multi-token atom before a quantifier", () => {
		expect(grammarOf(regexToGbnf("(ab)+"))).toBe('root ::= ( "a" "b" )+');
	});

	test("accepts and ignores lazy quantifiers", () => {
		expect(grammarOf(regexToGbnf("a+?"))).toBe('root ::= "a"+');
	});

	test("handles the dot wildcard", () => {
		expect(grammarOf(regexToGbnf(".*"))).toBe("root ::= .*");
	});

	test("handles escaped metacharacters and numeric escapes", () => {
		expect(grammarOf(regexToGbnf("\\.\\+"))).toBe('root ::= "." "+"');
		expect(grammarOf(regexToGbnf("\\x41"))).toBe('root ::= "A"');
		expect(grammarOf(regexToGbnf("\\u0041"))).toBe('root ::= "A"');
	});

	test("compiles the bundled presets", () => {
		for (const preset of CONSTRAINT_PRESETS) {
			const compiled = compileConstraint(preset.spec);
			expect(compiled.ok, `${preset.name} failed to compile`).toBe(true);
		}
	});

	test("rejects constructs a grammar cannot express", () => {
		expect(regexToGbnf("(?=x)").ok).toBe(false);
		expect(regexToGbnf("(?<name>x)").ok).toBe(false);
		expect(regexToGbnf("a\\1").ok).toBe(false);
		expect(regexToGbnf("\\bword\\b").ok).toBe(false);
	});

	test("rejects malformed patterns", () => {
		expect(regexToGbnf("").ok).toBe(false);
		expect(regexToGbnf("(ab").ok).toBe(false);
		expect(regexToGbnf("[ab").ok).toBe(false);
		expect(regexToGbnf("*a").ok).toBe(false);
		expect(regexToGbnf("a\\").ok).toBe(false);
		expect(regexToGbnf("a{5,2}").ok).toBe(false);
	});

	test("rejects repetition bounds beyond the sanity limit", () => {
		expect(regexToGbnf(`a{1,${MAX_REPEAT_BOUND + 1}}`).ok).toBe(false);
	});

	test("hex-escapes a literal hyphen instead of using \\-", () => {
		// llama.cpp does not accept `\-` and silently discards the whole grammar.
		expect(grammarOf(regexToGbnf("[-a]"))).toBe("root ::= [\\x2Da]");
		expect(grammarOf(regexToGbnf("[a-]"))).toBe("root ::= [a\\x2D]");
		expect(grammarOf(regexToGbnf("[a-z0-9_.-]"))).toBe(
			"root ::= [a-z0-9_.\\x2D]",
		);
	});
});

describe("spec compilation", () => {
	test("json uses a GBNF grammar", () => {
		const compiled = compileConstraint({ kind: "json" });
		expect(compiled.ok).toBe(true);
		if (compiled.ok) expect(compiled.fields.grammar).toBe(JSON_VALUE_GBNF);
	});

	test("json_object uses a grammar, not the unenforced response_format hint", () => {
		const compiled = compileConstraint({ kind: "json_object" });
		expect(compiled.ok).toBe(true);
		if (!compiled.ok) return;
		expect(compiled.fields.response_format).toBeUndefined();
		expect(compiled.fields.grammar).toBe(JSON_OBJECT_GBNF);
		expect(JSON_OBJECT_GBNF).toContain("root   ::= ws object ws");
	});

	test("json_schema wraps the schema in a strict response_format", () => {
		const schema = { type: "object", properties: {} };
		const compiled = compileConstraint({
			kind: "json_schema",
			name: "verdict",
			schema,
		});
		expect(compiled.ok).toBe(true);
		if (compiled.ok)
			expect(compiled.fields.response_format).toEqual({
				type: "json_schema",
				json_schema: { name: "verdict", strict: true, schema },
			});
	});

	test("json_schema sanitizes an unusable name", () => {
		const compiled = compileConstraint({
			kind: "json_schema",
			name: "not a valid name!",
			schema: { type: "object" },
		});
		expect(compiled.ok).toBe(true);
		if (compiled.ok)
			expect(
				(compiled.fields.response_format as { json_schema: { name: string } })
					.json_schema.name,
			).toBe("output");
	});

	test("gbnf requires a root rule", () => {
		expect(compileConstraint({ kind: "gbnf", grammar: 'x ::= "a"' }).ok).toBe(
			false,
		);
		expect(
			compileConstraint({ kind: "gbnf", grammar: 'root ::= "a"' }).ok,
		).toBe(true);
		expect(compileConstraint({ kind: "gbnf", grammar: "   " }).ok).toBe(false);
	});

	test("off compiles to no fields", () => {
		const compiled = compileConstraint({ kind: "off" });
		expect(compiled.ok).toBe(true);
		if (compiled.ok) expect(Object.keys(compiled.fields)).toEqual([]);
	});
});

describe("request stamping", () => {
	test("writes the compiled fields onto the body", () => {
		const body: Record<string, unknown> = { model: "m", messages: [] };
		const applied = applyConstraint(body, { kind: "choice", options: ["a", "b"] });
		expect(applied.ok).toBe(true);
		expect(body.grammar).toBe('root ::= "a" | "b"');
		expect(body.model).toBe("m");
	});

	test("clears a stale constraint before writing a new one", () => {
		const body: Record<string, unknown> = {
			grammar: "root ::= \"old\"",
			response_format: { type: "json_object" },
			json_schema: { type: "object" },
		};
		applyConstraint(body, { kind: "json_schema", name: "s", schema: {} });
		expect(body.grammar).toBeUndefined();
		expect(body.json_schema).toBeUndefined();
		expect((body.response_format as { type: string }).type).toBe("json_schema");
	});

	test("a failed compile leaves the body unconstrained", () => {
		const body: Record<string, unknown> = { grammar: 'root ::= "old"' };
		const applied = applyConstraint(body, { kind: "regex", pattern: "(?=x)" });
		expect(applied.ok).toBe(false);
		expect(body.grammar).toBeUndefined();
	});

	test("clearConstraint removes every known field", () => {
		const body: Record<string, unknown> = {
			grammar: "g",
			json_schema: {},
			response_format: {},
			keep: 1,
		};
		clearConstraint(body);
		expect(body).toEqual({ keep: 1 });
	});
});

describe("request targeting", () => {
	test("a body with no tools is tool-free", () => {
		expect(requestIsToolFree({})).toBe(true);
		expect(requestIsToolFree({ tools: [] })).toBe(true);
	});

	test("a body with tools is not tool-free unless tool_choice is none", () => {
		expect(requestIsToolFree({ tools: [{ type: "function" }] })).toBe(false);
		expect(
			requestIsToolFree({ tools: [{ type: "function" }], tool_choice: "none" }),
		).toBe(true);
	});

	test("always and answer modes constrain even tool-carrying requests", () => {
		const body = { tools: [{ type: "function" }] };
		expect(shouldConstrainRequest(body, "tool_free")).toBe(false);
		expect(shouldConstrainRequest(body, "always")).toBe(true);
		expect(shouldConstrainRequest(body, "answer")).toBe(true);
	});

	test("answer mode turns a tool-carrying request into an answer turn", () => {
		const body: Record<string, unknown> = {
			tools: [{ type: "function" }],
			tool_choice: "auto",
		};
		const applied = constrainRequest(body, { kind: "json" }, "answer");
		expect(applied.ok).toBe(true);
		expect(applied.skipped).toBeUndefined();
		expect(body.tool_choice).toBe("none");
		expect(body.grammar).toBe(JSON_VALUE_GBNF);
		// The tools stay in the body so the provider cache key does not move.
		expect(body.tools).toHaveLength(1);
	});

	test("answer mode leaves an already tool-free request alone", () => {
		const body: Record<string, unknown> = {};
		constrainRequest(body, { kind: "json" }, "answer");
		expect(body.tool_choice).toBeUndefined();
		expect(body.grammar).toBe(JSON_VALUE_GBNF);
	});

	test("tool_free mode skips and de-constrains a tool-carrying request", () => {
		const body: Record<string, unknown> = {
			tools: [{ type: "function" }],
			grammar: "root ::= \"stale\"",
		};
		const applied = constrainRequest(body, { kind: "json" }, "tool_free");
		expect(applied.skipped).toBe(true);
		expect(body.grammar).toBeUndefined();
		expect(body.tool_choice).toBeUndefined();
	});

	test("a constrained request has thinking turned off", () => {
		const body: Record<string, unknown> = {
			chat_template_kwargs: { keep: 1 },
			enable_thinking: true,
		};
		constrainRequest(body, { kind: "json" }, "answer");
		expect(body.chat_template_kwargs).toEqual({ keep: 1, enable_thinking: false });
		expect(body.enable_thinking).toBe(false);
	});

	test("a skipped request keeps its thinking settings", () => {
		const body: Record<string, unknown> = {
			tools: [{ type: "function" }],
			enable_thinking: true,
		};
		constrainRequest(body, { kind: "json" }, "tool_free");
		expect(body.enable_thinking).toBe(true);
		expect(body.chat_template_kwargs).toBeUndefined();
	});

	test("a constraint that fails to compile leaves thinking alone", () => {
		const body: Record<string, unknown> = { enable_thinking: true };
		constrainRequest(body, { kind: "regex", pattern: "(?=x)" }, "answer");
		expect(body.enable_thinking).toBe(true);
	});

	test("always mode constrains without touching tool_choice", () => {
		const body: Record<string, unknown> = {
			tools: [{ type: "function" }],
			tool_choice: "auto",
		};
		constrainRequest(body, { kind: "json" }, "always");
		expect(body.tool_choice).toBe("auto");
		expect(body.grammar).toBe(JSON_VALUE_GBNF);
	});
});

describe("presets and descriptions", () => {
	test("finds presets by exact name and by prefix", () => {
		expect(findPreset("yes-no")?.name).toBe("yes-no");
		expect(findPreset("commit")?.name).toBe("commit-message");
		expect(findPreset("nope")).toBeUndefined();
	});

	test("describes each spec kind on one line", () => {
		expect(describeConstraint({ kind: "off" })).toBe("off");
		expect(describeConstraint({ kind: "choice", options: ["a", "b"] })).toBe(
			"choice(a|b)",
		);
		expect(
			describeConstraint({ kind: "json_schema", name: "v", schema: {} }),
		).toBe("schema:v");
		expect(
			describeConstraint({ kind: "gbnf", grammar: 'root ::= "a"\nx ::= "b"' }),
		).toBe("gbnf(2 rules)");
	});
});

/**
 * Pure constrained-decoding helpers.
 *
 * This module has no omp/pi imports so grammar compilation and request
 * stamping can be tested without booting the agent runtime.
 *
 * llama.cpp's OpenAI-compatible endpoint accepts three mutually exclusive
 * constraint channels on a chat/completions body:
 *
 *   grammar          a GBNF string
 *   json_schema      a bare JSON Schema (llama.cpp native)
 *   response_format  {"type":"json_object"} or {"type":"json_schema", ...}
 *
 * Everything here compiles a user-facing {@link ConstraintSpec} down to one of
 * those channels, and nothing else touches the request.
 */

export type ConstraintSpec =
	| { kind: "off" }
	/** Any well-formed JSON value, enforced by GBNF. */
	| { kind: "json" }
	/** A JSON object, enforced by `response_format: {type: "json_object"}`. */
	| { kind: "json_object" }
	/** A JSON value matching a JSON Schema. */
	| { kind: "json_schema"; name: string; schema: Record<string, unknown> }
	/** Exactly one of a fixed list of literal strings. */
	| { kind: "choice"; options: string[] }
	/** A regular expression, compiled to GBNF. */
	| { kind: "regex"; pattern: string }
	/** A hand-written GBNF grammar. */
	| { kind: "gbnf"; grammar: string };

/** How long a constraint stays armed. */
export type ConstraintScope = "once" | "turn" | "session";

/**
 * Which provider requests a constraint is stamped onto.
 *
 * A grammar that forces prose or JSON will happily prevent the model from
 * emitting a tool call, which deadlocks an agentic loop — so the target is
 * about keeping the constraint away from turns that need to call tools.
 *
 * `answer`    constrain, and make this request an answer turn by setting
 *             `tool_choice: "none"`. The default: it always takes effect and
 *             can never produce a mangled tool call.
 * `tool_free` constrain only requests that already carry no tools. Safe inside
 *             an agent loop, but with tools enabled it rarely fires.
 * `always`    constrain every request, tools included. For grammars that leave
 *             room for a tool call, or for providers with no tools at all.
 */
export type ConstraintTarget = "answer" | "tool_free" | "always";

export type CompileResult =
	| { ok: true; fields: Record<string, unknown> }
	| { ok: false; error: string };

/** Every request key this module ever writes. */
export const CONSTRAINT_FIELDS = [
	"grammar",
	"json_schema",
	"response_format",
] as const;

/**
 * Largest repetition bound accepted from a regex. GBNF passes `{m,n}` straight
 * through to llama.cpp, so this is a sanity limit rather than an expansion cost.
 */
export const MAX_REPEAT_BOUND = 8192;

// ---------------------------------------------------------------------------
// GBNF fragments
// ---------------------------------------------------------------------------

/** Shared JSON productions; only the `root` rule differs between the two. */
const JSON_RULES = [
	'value  ::= object | array | string | number | "true" | "false" | "null"',
	'object ::= "{" ws ( member ( ws "," ws member )* ws )? "}"',
	'member ::= string ws ":" ws value',
	'array  ::= "[" ws ( value ( ws "," ws value )* ws )? "]"',
	'string ::= "\\"" char* "\\""',
	'char   ::= [^"\\\\] | "\\\\" ( ["\\\\/bfnrt] | "u" hex hex hex hex )',
	"hex    ::= [0-9a-fA-F]",
	'number ::= "-"? int frac? exp?',
	'int    ::= "0" | [1-9] [0-9]*',
	'frac   ::= "." [0-9]+',
	"exp    ::= [eE] [\\x2D+]? [0-9]+",
	"ws     ::= [ \\t\\n\\r]*",
].join("\n");

/** Any well-formed JSON value, with surrounding whitespace. */
export const JSON_VALUE_GBNF = `root   ::= ws value ws\n${JSON_RULES}`;

/**
 * A JSON object, with surrounding whitespace.
 *
 * This is a grammar rather than `response_format: {"type": "json_object"}`
 * because stock llama.cpp treats that response_format as an unenforced hint —
 * the model happily answers in prose — while a grammar is hard-enforced.
 */
export const JSON_OBJECT_GBNF = `root   ::= ws object ws\n${JSON_RULES}`;

// ---------------------------------------------------------------------------
// GBNF string quoting
// ---------------------------------------------------------------------------

/** Quote a literal as a GBNF terminal string. */
export function gbnfString(literal: string): string {
	let out = '"';
	for (const ch of literal) {
		const code = ch.codePointAt(0) ?? 0;
		if (ch === '"') out += '\\"';
		else if (ch === "\\") out += "\\\\";
		else if (ch === "\n") out += "\\n";
		else if (ch === "\r") out += "\\r";
		else if (ch === "\t") out += "\\t";
		else if (code < 0x20 || code === 0x7f)
			out += `\\u${code.toString(16).padStart(4, "0")}`;
		else out += ch;
	}
	return `${out}"`;
}

function hexEscape(code: number): string {
	return code <= 0xff
		? `\\x${code.toString(16).toUpperCase().padStart(2, "0")}`
		: `\\u${code.toString(16).toUpperCase().padStart(4, "0")}`;
}

/**
 * Escape one character for use inside a GBNF `[...]` character class.
 *
 * GBNF only recognizes `\n`, `\r`, `\t`, `\\`, `\"`, `\[`, `\]`, `\xNN` and
 * `\uNNNN`. Notably `\-` is *not* an escape: llama.cpp fails to parse the rule
 * and then silently drops the whole grammar, so range/negation metacharacters
 * go through a hex escape instead of a backslash.
 */
function gbnfClassChar(ch: string): string {
	const code = ch.codePointAt(0) ?? 0;
	if (ch === "]") return "\\]";
	if (ch === "[") return "\\[";
	if (ch === "\\") return "\\\\";
	if (ch === "\n") return "\\n";
	if (ch === "\r") return "\\r";
	if (ch === "\t") return "\\t";
	if (ch === "-" || ch === "^") return hexEscape(code);
	if (code < 0x20 || code === 0x7f) return hexEscape(code);
	return ch;
}

// ---------------------------------------------------------------------------
// choice → GBNF
// ---------------------------------------------------------------------------

/** `root ::= "a" | "b" | "c"` — exactly one of a fixed set of strings. */
export function choiceToGbnf(options: readonly string[]): CompileResult {
	const cleaned = options.map((option) => option.trim()).filter(Boolean);
	if (cleaned.length === 0)
		return { ok: false, error: "a choice constraint needs at least one option" };
	const unique = [...new Set(cleaned)];
	return {
		ok: true,
		fields: {
			grammar: `root ::= ${unique.map(gbnfString).join(" | ")}`,
		},
	};
}

// ---------------------------------------------------------------------------
// regex → GBNF
// ---------------------------------------------------------------------------

type Node =
	| { t: "alt"; nodes: Node[] }
	| { t: "seq"; nodes: Node[] }
	| { t: "rep"; node: Node; min: number; max: number }
	| { t: "class"; body: string }
	| { t: "any" }
	| { t: "lit"; text: string };

const CLASS_SHORTHAND: Record<string, string> = {
	d: "0-9",
	w: "0-9A-Za-z_",
	s: " \\t\\n\\r",
};

const NEGATED_SHORTHAND: Record<string, string> = {
	D: "0-9",
	W: "0-9A-Za-z_",
	S: " \\t\\n\\r",
};

const SIMPLE_ESCAPES: Record<string, string> = {
	n: "\n",
	r: "\r",
	t: "\t",
	f: "\f",
	v: "\v",
	"0": "\0",
};

class RegexError extends Error {}

class RegexParser {
	private index = 0;

	constructor(private readonly src: string) {}

	parse(): Node {
		// A leading `^` and trailing `$` are redundant: a GBNF root is anchored.
		if (this.src.startsWith("^")) this.index = 1;
		const node = this.parseAlternation();
		if (this.index < this.src.length && this.peek() === "$") this.index += 1;
		if (this.index < this.src.length)
			throw new RegexError(
				`unexpected "${this.peek()}" at position ${this.index}`,
			);
		return node;
	}

	private peek(): string {
		return this.src[this.index] ?? "";
	}

	private parseAlternation(): Node {
		const branches = [this.parseSequence()];
		while (this.peek() === "|") {
			this.index += 1;
			branches.push(this.parseSequence());
		}
		return branches.length === 1 ? branches[0] : { t: "alt", nodes: branches };
	}

	private parseSequence(): Node {
		const nodes: Node[] = [];
		while (this.index < this.src.length) {
			const ch = this.peek();
			if (ch === "|" || ch === ")") break;
			if (ch === "$" && this.index === this.src.length - 1) break;
			nodes.push(this.parseQuantified());
		}
		if (nodes.length === 1) return nodes[0];
		return { t: "seq", nodes };
	}

	private parseQuantified(): Node {
		const atom = this.parseAtom();
		const ch = this.peek();
		let min: number | undefined;
		let max: number | undefined;
		if (ch === "*") {
			this.index += 1;
			min = 0;
			max = Number.POSITIVE_INFINITY;
		} else if (ch === "+") {
			this.index += 1;
			min = 1;
			max = Number.POSITIVE_INFINITY;
		} else if (ch === "?") {
			this.index += 1;
			min = 0;
			max = 1;
		} else if (ch === "{") {
			const parsed = this.tryParseBraceQuantifier();
			if (parsed) {
				min = parsed.min;
				max = parsed.max;
			}
		}
		if (min === undefined || max === undefined) return atom;
		// A trailing `?` / `+` only selects laziness or possessiveness, which a
		// context-free grammar has no way to express. Accept and ignore it.
		if (this.peek() === "?" || this.peek() === "+") this.index += 1;
		if (max < min)
			throw new RegexError(`repetition {${min},${max}} has max below min`);
		return { t: "rep", node: atom, min, max };
	}

	private tryParseBraceQuantifier():
		| { min: number; max: number }
		| undefined {
		const match = /^\{(\d+)(,(\d*)?)?\}/.exec(this.src.slice(this.index));
		if (!match) return undefined;
		this.index += match[0].length;
		const min = Number(match[1]);
		if (match[2] === undefined) return { min, max: min };
		if (!match[3]) return { min, max: Number.POSITIVE_INFINITY };
		return { min, max: Number(match[3]) };
	}

	private parseAtom(): Node {
		const ch = this.peek();
		if (ch === "(") return this.parseGroup();
		if (ch === "[") return this.parseClass();
		if (ch === ".") {
			this.index += 1;
			return { t: "any" };
		}
		if (ch === "\\") return this.parseEscape();
		if (ch === "^" || ch === "$")
			throw new RegexError(
				"anchors are only supported at the very start and end of the pattern",
			);
		if (ch === "*" || ch === "+" || ch === "?")
			throw new RegexError(`quantifier "${ch}" has nothing to repeat`);
		this.index += 1;
		return { t: "lit", text: ch };
	}

	private parseGroup(): Node {
		this.index += 1; // consume "("
		if (this.src.startsWith("?:", this.index)) this.index += 2;
		else if (this.peek() === "?")
			throw new RegexError(
				"lookaround and named groups are not expressible as a grammar",
			);
		const inner = this.parseAlternation();
		if (this.peek() !== ")") throw new RegexError("unbalanced (");
		this.index += 1;
		return inner;
	}

	private parseClass(): Node {
		this.index += 1; // consume "["
		let negated = false;
		if (this.peek() === "^") {
			negated = true;
			this.index += 1;
		}
		let body = "";
		let closed = false;
		while (this.index < this.src.length) {
			const ch = this.src[this.index];
			if (ch === "]") {
				this.index += 1;
				closed = true;
				break;
			}
			if (ch === "\\") {
				const next = this.src[this.index + 1] ?? "";
				this.index += 2;
				if (next in CLASS_SHORTHAND) body += CLASS_SHORTHAND[next];
				else if (next in NEGATED_SHORTHAND)
					throw new RegexError(
						`\\${next} cannot be combined inside a character class`,
					);
				else if (next in SIMPLE_ESCAPES)
					body += gbnfClassChar(SIMPLE_ESCAPES[next]);
				else if (next === "x" || next === "u") {
					this.index -= 2;
					body += gbnfClassChar(this.readNumericEscape());
				} else body += gbnfClassChar(next);
				continue;
			}
			this.index += 1;
			// `-` between two members is a range; keep it verbatim there.
			if (ch === "-" && body.length > 0 && this.peek() !== "]") body += "-";
			else body += gbnfClassChar(ch);
		}
		if (!closed) throw new RegexError("unbalanced [");
		if (body === "") throw new RegexError("empty character class");
		return { t: "class", body: negated ? `^${body}` : body };
	}

	private readNumericEscape(): string {
		// positioned at the backslash
		const kind = this.src[this.index + 1];
		const width = kind === "x" ? 2 : 4;
		const digits = this.src.slice(this.index + 2, this.index + 2 + width);
		if (!new RegExp(`^[0-9a-fA-F]{${width}}$`).test(digits))
			throw new RegexError(`malformed \\${kind} escape`);
		this.index += 2 + width;
		return String.fromCodePoint(Number.parseInt(digits, 16));
	}

	private parseEscape(): Node {
		const next = this.src[this.index + 1] ?? "";
		if (next === "") throw new RegexError("pattern ends with a backslash");
		if (next in CLASS_SHORTHAND) {
			this.index += 2;
			return { t: "class", body: CLASS_SHORTHAND[next] };
		}
		if (next in NEGATED_SHORTHAND) {
			this.index += 2;
			return { t: "class", body: `^${NEGATED_SHORTHAND[next]}` };
		}
		if (next === "x" || next === "u")
			return { t: "lit", text: this.readNumericEscape() };
		if (next in SIMPLE_ESCAPES) {
			this.index += 2;
			return { t: "lit", text: SIMPLE_ESCAPES[next] };
		}
		if (/[bBAZzkpP1-9]/.test(next))
			throw new RegexError(
				`\\${next} (backreference, boundary or property escape) is not expressible as a grammar`,
			);
		this.index += 2;
		return { t: "lit", text: next };
	}
}

function renderAtomic(node: Node): string {
	const rendered = render(node);
	if (node.t === "class" || node.t === "any") return rendered;
	if (node.t === "lit" && [...node.text].length === 1) return rendered;
	return `( ${rendered} )`;
}

function render(node: Node): string {
	switch (node.t) {
		case "lit":
			return gbnfString(node.text);
		case "any":
			return ".";
		case "class":
			return `[${node.body}]`;
		case "alt":
			return node.nodes.map(render).join(" | ");
		case "seq":
			return node.nodes.length === 0
				? '""'
				: node.nodes
						.map((child) => (child.t === "alt" ? `( ${render(child)} )` : render(child)))
						.join(" ");
		case "rep": {
			const inner = renderAtomic(node.node);
			if (node.min === 0 && node.max === Number.POSITIVE_INFINITY)
				return `${inner}*`;
			if (node.min === 1 && node.max === Number.POSITIVE_INFINITY)
				return `${inner}+`;
			if (node.min === 0 && node.max === 1) return `${inner}?`;
			if (node.min > MAX_REPEAT_BOUND)
				throw new RegexError(
					`repetition lower bound ${node.min} exceeds ${MAX_REPEAT_BOUND}`,
				);
			// GBNF has native bounded repetition, so no expansion is needed.
			if (node.max === Number.POSITIVE_INFINITY) return `${inner}{${node.min},}`;
			if (node.max > MAX_REPEAT_BOUND)
				throw new RegexError(
					`repetition upper bound ${node.max} exceeds ${MAX_REPEAT_BOUND}`,
				);
			if (node.min === node.max) return `${inner}{${node.min}}`;
			return `${inner}{${node.min},${node.max}}`;
		}
	}
}

/** Compile a regular-expression subset into an anchored GBNF grammar. */
export function regexToGbnf(pattern: string): CompileResult {
	if (pattern.trim() === "")
		return { ok: false, error: "the regex pattern is empty" };
	try {
		const node = new RegexParser(pattern).parse();
		return { ok: true, fields: { grammar: `root ::= ${render(node)}` } };
	} catch (error) {
		if (error instanceof RegexError)
			return { ok: false, error: `regex: ${error.message}` };
		throw error;
	}
}

// ---------------------------------------------------------------------------
// Spec → request fields
// ---------------------------------------------------------------------------

function looksLikeSchema(schema: unknown): schema is Record<string, unknown> {
	return typeof schema === "object" && schema !== null && !Array.isArray(schema);
}

/** Compile a spec into the exact provider-request fields it needs. */
export function compileConstraint(spec: ConstraintSpec): CompileResult {
	switch (spec.kind) {
		case "off":
			return { ok: true, fields: {} };
		case "json":
			return { ok: true, fields: { grammar: JSON_VALUE_GBNF } };
		case "json_object":
			return { ok: true, fields: { grammar: JSON_OBJECT_GBNF } };
		case "json_schema": {
			if (!looksLikeSchema(spec.schema))
				return { ok: false, error: "the JSON Schema must be an object" };
			const name = /^[A-Za-z0-9_-]{1,64}$/.test(spec.name) ? spec.name : "output";
			return {
				ok: true,
				fields: {
					response_format: {
						type: "json_schema",
						json_schema: { name, strict: true, schema: spec.schema },
					},
				},
			};
		}
		case "choice":
			return choiceToGbnf(spec.options);
		case "regex":
			return regexToGbnf(spec.pattern);
		case "gbnf": {
			const grammar = spec.grammar.trim();
			if (grammar === "")
				return { ok: false, error: "the GBNF grammar is empty" };
			if (!/(^|\n)\s*root\s*::=/.test(grammar))
				return { ok: false, error: "the GBNF grammar has no `root ::=` rule" };
			return { ok: true, fields: { grammar } };
		}
	}
}

/** Strip every constraint field this module knows about. */
export function clearConstraint(
	target: Record<string, unknown>,
): Record<string, unknown> {
	for (const field of CONSTRAINT_FIELDS) delete target[field];
	return target;
}

/**
 * Stamp a compiled constraint onto a provider request body.
 *
 * Always clears the constraint fields first so a stale grammar from an earlier
 * turn can never leak into a request that should be unconstrained.
 */
export function applyConstraint(
	target: Record<string, unknown>,
	spec: ConstraintSpec,
): CompileResult {
	const compiled = compileConstraint(spec);
	clearConstraint(target);
	if (!compiled.ok) return compiled;
	Object.assign(target, compiled.fields);
	return compiled;
}

/** True when the request carries no tools, i.e. it can only produce prose. */
export function requestIsToolFree(target: Record<string, unknown>): boolean {
	const tools = target.tools;
	if (!Array.isArray(tools) || tools.length === 0) return true;
	// `tool_choice: "none"` means the provider will not emit a call either.
	return target.tool_choice === "none";
}

/** Decide whether a constraint should be stamped onto this particular body. */
export function shouldConstrainRequest(
	target: Record<string, unknown>,
	targetMode: ConstraintTarget,
): boolean {
	if (targetMode === "always" || targetMode === "answer") return true;
	return requestIsToolFree(target);
}

/**
 * Turn off thinking for one request.
 *
 * A grammar describes the final answer, so it forbids the `<think>` prefix a
 * reasoning model would open with. llama.cpp's chat parser still expects that
 * channel and files the whole constrained output under `reasoning_content`,
 * leaving `content` empty — the answer silently disappears from the harness.
 * Verified against llama.cpp b9610: the same `root ::= "yes" | "no"` request
 * returns `content: "yes"` with thinking off and `content: ""` with it on.
 */
export function disableThinking(
	target: Record<string, unknown>,
): Record<string, unknown> {
	const templateArgs =
		typeof target.chat_template_kwargs === "object" &&
		target.chat_template_kwargs !== null &&
		!Array.isArray(target.chat_template_kwargs)
			? (target.chat_template_kwargs as Record<string, unknown>)
			: {};
	target.chat_template_kwargs = { ...templateArgs, enable_thinking: false };
	if ("enable_thinking" in target) target.enable_thinking = false;
	return target;
}

/**
 * Stamp a constraint according to the target mode, turning the request into an
 * answer turn first when the mode calls for it.
 *
 * Returns `{ok: true, fields: {}}` with the body left untouched when the mode
 * says this particular request should stay unconstrained.
 */
export function constrainRequest(
	target: Record<string, unknown>,
	spec: ConstraintSpec,
	targetMode: ConstraintTarget,
): CompileResult & { skipped?: true } {
	if (!shouldConstrainRequest(target, targetMode)) {
		clearConstraint(target);
		return { ok: true, fields: {}, skipped: true };
	}
	if (targetMode === "answer" && !requestIsToolFree(target))
		target.tool_choice = "none";
	const applied = applyConstraint(target, spec);
	if (applied.ok) disableThinking(target);
	return applied;
}

/** One-line human description of a spec. */
export function describeConstraint(spec: ConstraintSpec): string {
	switch (spec.kind) {
		case "off":
			return "off";
		case "json":
			return "json (any JSON value)";
		case "json_object":
			return "json-object";
		case "json_schema":
			return `schema:${spec.name}`;
		case "choice":
			return `choice(${spec.options.join("|")})`;
		case "regex":
			return `regex(${spec.pattern.length > 48 ? `${spec.pattern.slice(0, 45)}…` : spec.pattern})`;
		case "gbnf": {
			const rules = spec.grammar.split("\n").filter((line) => line.includes("::=")).length;
			return `gbnf(${rules} rule${rules === 1 ? "" : "s"})`;
		}
	}
}

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

export interface ConstraintPreset {
	name: string;
	blurb: string;
	spec: ConstraintSpec;
}

export const CONSTRAINT_PRESETS: ConstraintPreset[] = [
	{
		name: "json",
		blurb: "Any well-formed JSON value (GBNF).",
		spec: { kind: "json" },
	},
	{
		name: "json-object",
		blurb: "A JSON object (GBNF).",
		spec: { kind: "json_object" },
	},
	{
		name: "yes-no",
		blurb: "Exactly `yes` or `no`.",
		spec: { kind: "choice", options: ["yes", "no"] },
	},
	{
		name: "line",
		blurb: "One line of prose, no newlines, ≤ 400 chars.",
		spec: { kind: "regex", pattern: "[^\\n]{1,400}" },
	},
	{
		name: "integer",
		blurb: "A bare integer.",
		spec: { kind: "regex", pattern: "-?[0-9]{1,18}" },
	},
	{
		name: "number",
		blurb: "A bare decimal number.",
		spec: { kind: "regex", pattern: "-?[0-9]{1,18}(\\.[0-9]{1,10})?" },
	},
	{
		name: "commit-message",
		blurb: "A Conventional Commits subject line.",
		spec: {
			kind: "regex",
			pattern:
				"(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\\([a-z0-9_.-]{1,24}\\))?: [^\\n]{1,64}",
		},
	},
	{
		name: "bullets",
		blurb: "A markdown bullet list, 1–12 items.",
		spec: {
			kind: "regex",
			pattern: "- [^\\n]{1,160}(\\n- [^\\n]{1,160}){0,11}",
		},
	},
	{
		name: "verdict",
		blurb: "{ pass: boolean, reason: string } — for review/judge turns.",
		spec: {
			kind: "json_schema",
			name: "verdict",
			schema: {
				type: "object",
				properties: {
					pass: { type: "boolean" },
					reason: { type: "string" },
				},
				required: ["pass", "reason"],
				additionalProperties: false,
			},
		},
	},
	{
		name: "file-list",
		blurb: "{ files: string[] } — for discovery turns.",
		spec: {
			kind: "json_schema",
			name: "file_list",
			schema: {
				type: "object",
				properties: {
					files: { type: "array", items: { type: "string" }, maxItems: 200 },
				},
				required: ["files"],
				additionalProperties: false,
			},
		},
	},
	{
		name: "patch-plan",
		blurb: "{ changes: [{ file, rationale }] } — for edit planning.",
		spec: {
			kind: "json_schema",
			name: "patch_plan",
			schema: {
				type: "object",
				properties: {
					changes: {
						type: "array",
						minItems: 1,
						maxItems: 40,
						items: {
							type: "object",
							properties: {
								file: { type: "string" },
								rationale: { type: "string" },
							},
							required: ["file", "rationale"],
							additionalProperties: false,
						},
					},
				},
				required: ["changes"],
				additionalProperties: false,
			},
		},
	},
];

export function findPreset(name: string): ConstraintPreset | undefined {
	const wanted = name.trim().toLowerCase();
	return (
		CONSTRAINT_PRESETS.find((preset) => preset.name === wanted) ??
		CONSTRAINT_PRESETS.find((preset) => preset.name.startsWith(wanted))
	);
}

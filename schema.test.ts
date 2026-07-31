import { describe, expect, test } from "bun:test";
import {
	buildRepairMessage,
	extractJson,
	parseSchemaText,
	validate,
	validateResponse,
} from "./schema";

describe("extractJson", () => {
	test("parses a bare JSON value", () => {
		const result = extractJson('{"a":1}');
		expect(result.ok).toBe(true);
		if (result.ok) expect(result.value).toEqual({ a: 1 });
	});

	test("unwraps a fenced code block", () => {
		const result = extractJson('here you go:\n```json\n{"a": 1}\n```\n');
		expect(result.ok).toBe(true);
		if (result.ok) expect(result.value).toEqual({ a: 1 });
	});

	test("finds the first balanced object inside prose", () => {
		const result = extractJson('Sure! {"a": {"b": [1,2]}} — done.');
		expect(result.ok).toBe(true);
		if (result.ok) expect(result.value).toEqual({ a: { b: [1, 2] } });
	});

	test("is not fooled by braces inside strings", () => {
		const result = extractJson('note {"a": "} not the end"} tail');
		expect(result.ok).toBe(true);
		if (result.ok) expect(result.value).toEqual({ a: "} not the end" });
	});

	test("handles arrays and escaped quotes", () => {
		const array = extractJson('prefix [1, "a\\"b"] suffix');
		expect(array.ok).toBe(true);
		if (array.ok) expect(array.value).toEqual([1, 'a"b']);
	});

	test("fails on text with no JSON", () => {
		expect(extractJson("just prose").ok).toBe(false);
		expect(extractJson("").ok).toBe(false);
	});
});

describe("validate", () => {
	const schema = {
		type: "object",
		properties: {
			name: { type: "string", minLength: 1 },
			count: { type: "integer", minimum: 0, maximum: 10 },
			tags: { type: "array", items: { type: "string" }, maxItems: 3 },
		},
		required: ["name", "count"],
		additionalProperties: false,
	};

	test("accepts a conforming value", () => {
		expect(validate({ name: "a", count: 3, tags: ["x"] }, schema).ok).toBe(true);
	});

	test("reports missing required properties", () => {
		const result = validate({ name: "a" }, schema);
		expect(result.ok).toBe(false);
		if (!result.ok) expect(result.errors[0]).toContain('missing required property "count"');
	});

	test("reports type mismatches with a path", () => {
		const result = validate({ name: 1, count: 0 }, schema);
		expect(result.ok).toBe(false);
		if (!result.ok) expect(result.errors[0]).toContain("name: expected string");
	});

	test("distinguishes integer from number", () => {
		expect(validate(1.5, { type: "integer" }).ok).toBe(false);
		expect(validate(1.5, { type: "number" }).ok).toBe(true);
		expect(validate(2, { type: "number" }).ok).toBe(true);
	});

	test("rejects unexpected properties when additionalProperties is false", () => {
		const result = validate({ name: "a", count: 1, extra: true }, schema);
		expect(result.ok).toBe(false);
		if (!result.ok) expect(result.errors[0]).toContain('unexpected property "extra"');
	});

	test("validates nested array items with indexed paths", () => {
		const result = validate({ name: "a", count: 1, tags: ["x", 2] }, schema);
		expect(result.ok).toBe(false);
		if (!result.ok) expect(result.errors[0]).toContain("tags[1]");
	});

	test("enforces bounds, lengths, patterns and multiples", () => {
		expect(validate(11, { type: "integer", maximum: 10 }).ok).toBe(false);
		expect(validate(-1, { type: "integer", minimum: 0 }).ok).toBe(false);
		expect(validate(5, { exclusiveMaximum: 5 }).ok).toBe(false);
		expect(validate(5, { exclusiveMinimum: 5 }).ok).toBe(false);
		expect(validate(7, { multipleOf: 3 }).ok).toBe(false);
		expect(validate(9, { multipleOf: 3 }).ok).toBe(true);
		expect(validate("abcd", { maxLength: 3 }).ok).toBe(false);
		expect(validate("abc", { pattern: "^a" }).ok).toBe(true);
		expect(validate("bbc", { pattern: "^a" }).ok).toBe(false);
	});

	test("handles enum and const", () => {
		expect(validate("a", { enum: ["a", "b"] }).ok).toBe(true);
		expect(validate("c", { enum: ["a", "b"] }).ok).toBe(false);
		expect(validate(7, { const: 7 }).ok).toBe(true);
		expect(validate(8, { const: 7 }).ok).toBe(false);
	});

	test("handles anyOf, oneOf, allOf and not", () => {
		expect(validate("a", { anyOf: [{ type: "string" }, { type: "number" }] }).ok).toBe(
			true,
		);
		expect(validate(true, { anyOf: [{ type: "string" }, { type: "number" }] }).ok).toBe(
			false,
		);
		expect(validate(1, { oneOf: [{ type: "integer" }, { type: "number" }] }).ok).toBe(
			false,
		);
		expect(validate("a", { allOf: [{ type: "string" }, { minLength: 1 }] }).ok).toBe(
			true,
		);
		expect(validate("a", { not: { type: "string" } }).ok).toBe(false);
	});

	test("supports nullable and union types", () => {
		expect(validate(null, { type: "string", nullable: true }).ok).toBe(true);
		expect(validate(null, { type: ["string", "null"] }).ok).toBe(true);
		expect(validate(null, { type: "string" }).ok).toBe(false);
	});

	test("enforces uniqueItems and prefixItems", () => {
		expect(validate([1, 1], { type: "array", uniqueItems: true }).ok).toBe(false);
		expect(
			validate([1, "a"], { prefixItems: [{ type: "integer" }, { type: "string" }] })
				.ok,
		).toBe(true);
		expect(
			validate(["a", "a"], { prefixItems: [{ type: "integer" }] }).ok,
		).toBe(false);
	});

	test("ignores keywords it does not know", () => {
		expect(validate({ a: 1 }, { title: "x", $comment: "y", format: "email" }).ok).toBe(
			true,
		);
	});

	test("collects every failure, not just the first", () => {
		const result = validate({ count: "x", extra: 1 }, schema);
		expect(result.ok).toBe(false);
		if (!result.ok) expect(result.errors.length).toBeGreaterThan(1);
	});
});

describe("validateResponse", () => {
	const schema = {
		type: "object",
		properties: { pass: { type: "boolean" } },
		required: ["pass"],
	};

	test("accepts a fenced, conforming answer", () => {
		const result = validateResponse('```json\n{"pass": true}\n```', schema);
		expect(result.ok).toBe(true);
		expect(result.value).toEqual({ pass: true });
	});

	test("reports the parse failure when there is no JSON", () => {
		const result = validateResponse("nope", schema);
		expect(result.ok).toBe(false);
		if (!result.ok) expect(result.errors[0]).toContain("no parseable JSON");
	});

	test("reports schema failures and still returns the parsed value", () => {
		const result = validateResponse('{"pass": "yes"}', schema);
		expect(result.ok).toBe(false);
		expect(result.value).toEqual({ pass: "yes" });
	});
});

describe("buildRepairMessage", () => {
	test("lists the errors and embeds the schema", () => {
		const message = buildRepairMessage(["a: bad", "b: worse"], { type: "object" });
		expect(message).toContain("- a: bad");
		expect(message).toContain("- b: worse");
		expect(message).toContain('"type": "object"');
		expect(message).toContain("corrected JSON value only");
	});

	test("truncates a long error list", () => {
		const errors = Array.from({ length: 12 }, (_, i) => `e${i}`);
		const message = buildRepairMessage(errors, {}, 3);
		expect(message).toContain("…and 9 more");
	});
});

describe("parseSchemaText", () => {
	test("accepts an object schema", () => {
		const result = parseSchemaText('{"type":"object"}');
		expect(result.ok).toBe(true);
		if (result.ok) expect(result.schema).toEqual({ type: "object" });
	});

	test("rejects a non-object schema and unparseable text", () => {
		expect(parseSchemaText("[1,2]").ok).toBe(false);
		expect(parseSchemaText("nope").ok).toBe(false);
	});
});

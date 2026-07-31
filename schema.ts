/**
 * Dependency-free JSON extraction and JSON Schema validation.
 *
 * Grammar-constrained decoding already guarantees shape when the provider
 * supports it. This module is the belt to that suspenders: it re-checks the
 * text the model actually produced so a provider that silently ignores
 * `response_format`, or a schema feature llama.cpp declines to enforce, still
 * gets caught and repaired instead of flowing downstream as bad data.
 *
 * Supported keywords: type, enum, const, required, properties,
 * additionalProperties, items, prefixItems, minItems, maxItems, uniqueItems,
 * minimum, maximum, exclusiveMinimum, exclusiveMaximum, multipleOf, minLength,
 * maxLength, pattern, anyOf, oneOf, allOf, not, nullable. Anything else is
 * ignored rather than treated as a failure.
 */

export type JsonSchema = Record<string, unknown>;

export type ValidationResult =
	| { ok: true }
	| { ok: false; errors: string[] };

export type ExtractResult =
	| { ok: true; value: unknown; text: string }
	| { ok: false; error: string };

const FENCE = /```(?:json|jsonc|json5)?\s*\n([\s\S]*?)```/i;

/**
 * Pull a JSON value out of model prose: a fenced block, the whole string, or
 * the first balanced object/array in it.
 */
export function extractJson(text: string): ExtractResult {
	const candidates: string[] = [];
	const fenced = FENCE.exec(text);
	if (fenced) candidates.push(fenced[1]);
	candidates.push(text.trim());
	const balanced = firstBalanced(text);
	if (balanced) candidates.push(balanced);

	for (const candidate of candidates) {
		const trimmed = candidate.trim();
		if (trimmed === "") continue;
		try {
			return { ok: true, value: JSON.parse(trimmed), text: trimmed };
		} catch {
			// try the next candidate
		}
	}
	return { ok: false, error: "no parseable JSON value found in the response" };
}

/** Scan for the first balanced `{...}` or `[...]`, respecting string literals. */
function firstBalanced(text: string): string | undefined {
	const start = text.search(/[[{]/);
	if (start < 0) return undefined;
	const open = text[start];
	const close = open === "{" ? "}" : "]";
	let depth = 0;
	let inString = false;
	let escaped = false;
	for (let i = start; i < text.length; i += 1) {
		const ch = text[i];
		if (inString) {
			if (escaped) escaped = false;
			else if (ch === "\\") escaped = true;
			else if (ch === '"') inString = false;
			continue;
		}
		if (ch === '"') inString = true;
		else if (ch === open) depth += 1;
		else if (ch === close) {
			depth -= 1;
			if (depth === 0) return text.slice(start, i + 1);
		}
	}
	return undefined;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function typeOf(value: unknown): string {
	if (value === null) return "null";
	if (Array.isArray(value)) return "array";
	if (typeof value === "number")
		return Number.isInteger(value) ? "integer" : "number";
	return typeof value;
}

function matchesType(value: unknown, expected: string): boolean {
	const actual = typeOf(value);
	if (expected === "number") return actual === "number" || actual === "integer";
	return actual === expected;
}

function deepEqual(a: unknown, b: unknown): boolean {
	if (a === b) return true;
	if (Array.isArray(a) && Array.isArray(b))
		return a.length === b.length && a.every((item, i) => deepEqual(item, b[i]));
	if (isRecord(a) && isRecord(b)) {
		const keys = Object.keys(a);
		return (
			keys.length === Object.keys(b).length &&
			keys.every((key) => deepEqual(a[key], b[key]))
		);
	}
	return false;
}

function num(schema: JsonSchema, key: string): number | undefined {
	const value = schema[key];
	return typeof value === "number" ? value : undefined;
}

function collect(
	value: unknown,
	schema: unknown,
	path: string,
	errors: string[],
): void {
	if (schema === true || schema === undefined) return;
	if (schema === false) {
		errors.push(`${path}: no value is allowed here`);
		return;
	}
	if (!isRecord(schema)) return;

	const at = path || "<root>";

	if (Array.isArray(schema.allOf))
		for (const sub of schema.allOf) collect(value, sub, path, errors);

	if (Array.isArray(schema.anyOf)) {
		const matched = schema.anyOf.some((sub) => validate(value, sub).ok);
		if (!matched) errors.push(`${at}: does not match any anyOf branch`);
	}

	if (Array.isArray(schema.oneOf)) {
		const matches = schema.oneOf.filter((sub) => validate(value, sub).ok).length;
		if (matches !== 1)
			errors.push(`${at}: matches ${matches} oneOf branches, expected exactly 1`);
	}

	if (schema.not !== undefined && validate(value, schema.not).ok)
		errors.push(`${at}: matches a forbidden "not" schema`);

	const nullable = schema.nullable === true;
	if (nullable && value === null) return;

	if (schema.type !== undefined) {
		const expected = Array.isArray(schema.type)
			? (schema.type as unknown[]).filter(
					(entry): entry is string => typeof entry === "string",
				)
			: typeof schema.type === "string"
				? [schema.type]
				: [];
		if (expected.length > 0 && !expected.some((t) => matchesType(value, t)))
			errors.push(
				`${at}: expected ${expected.join(" or ")}, got ${typeOf(value)}`,
			);
	}

	if (Array.isArray(schema.enum) && !schema.enum.some((e) => deepEqual(e, value)))
		errors.push(`${at}: ${JSON.stringify(value)} is not one of the allowed values`);

	if ("const" in schema && !deepEqual(schema.const, value))
		errors.push(`${at}: must equal ${JSON.stringify(schema.const)}`);

	if (typeof value === "string") {
		const minLength = num(schema, "minLength");
		const maxLength = num(schema, "maxLength");
		if (minLength !== undefined && value.length < minLength)
			errors.push(`${at}: shorter than minLength ${minLength}`);
		if (maxLength !== undefined && value.length > maxLength)
			errors.push(`${at}: longer than maxLength ${maxLength}`);
		if (typeof schema.pattern === "string") {
			let regex: RegExp | undefined;
			try {
				regex = new RegExp(schema.pattern);
			} catch {
				regex = undefined;
			}
			if (regex && !regex.test(value))
				errors.push(`${at}: does not match pattern ${schema.pattern}`);
		}
	}

	if (typeof value === "number") {
		const minimum = num(schema, "minimum");
		const maximum = num(schema, "maximum");
		const exclusiveMinimum = num(schema, "exclusiveMinimum");
		const exclusiveMaximum = num(schema, "exclusiveMaximum");
		const multipleOf = num(schema, "multipleOf");
		if (minimum !== undefined && value < minimum)
			errors.push(`${at}: below minimum ${minimum}`);
		if (maximum !== undefined && value > maximum)
			errors.push(`${at}: above maximum ${maximum}`);
		if (exclusiveMinimum !== undefined && value <= exclusiveMinimum)
			errors.push(`${at}: must be greater than ${exclusiveMinimum}`);
		if (exclusiveMaximum !== undefined && value >= exclusiveMaximum)
			errors.push(`${at}: must be less than ${exclusiveMaximum}`);
		if (
			multipleOf !== undefined &&
			multipleOf > 0 &&
			Math.abs(value / multipleOf - Math.round(value / multipleOf)) > 1e-9
		)
			errors.push(`${at}: is not a multiple of ${multipleOf}`);
	}

	if (Array.isArray(value)) {
		const minItems = num(schema, "minItems");
		const maxItems = num(schema, "maxItems");
		if (minItems !== undefined && value.length < minItems)
			errors.push(`${at}: has ${value.length} items, minItems is ${minItems}`);
		if (maxItems !== undefined && value.length > maxItems)
			errors.push(`${at}: has ${value.length} items, maxItems is ${maxItems}`);
		if (schema.uniqueItems === true) {
			const seen: unknown[] = [];
			for (const item of value) {
				if (seen.some((other) => deepEqual(other, item))) {
					errors.push(`${at}: contains duplicate items`);
					break;
				}
				seen.push(item);
			}
		}
		const prefix = Array.isArray(schema.prefixItems) ? schema.prefixItems : [];
		value.forEach((item, index) => {
			const sub = index < prefix.length ? prefix[index] : schema.items;
			if (sub !== undefined) collect(item, sub, `${path}[${index}]`, errors);
		});
	}

	if (isRecord(value)) {
		const properties = isRecord(schema.properties) ? schema.properties : {};
		if (Array.isArray(schema.required))
			for (const key of schema.required)
				if (typeof key === "string" && !(key in value))
					errors.push(`${at}: missing required property "${key}"`);
		for (const [key, item] of Object.entries(value)) {
			const sub = properties[key];
			const childPath = path ? `${path}.${key}` : key;
			if (sub !== undefined) {
				collect(item, sub, childPath, errors);
				continue;
			}
			if (schema.additionalProperties === false)
				errors.push(`${at}: unexpected property "${key}"`);
			else if (schema.additionalProperties !== undefined)
				collect(item, schema.additionalProperties, childPath, errors);
		}
	}
}

/** Validate a parsed value against a JSON Schema subset. */
export function validate(value: unknown, schema: unknown): ValidationResult {
	const errors: string[] = [];
	collect(value, schema, "", errors);
	return errors.length === 0 ? { ok: true } : { ok: false, errors };
}

/** Extract JSON from model text, then validate it. */
export function validateResponse(
	text: string,
	schema: unknown,
): ValidationResult & { value?: unknown } {
	const extracted = extractJson(text);
	if (!extracted.ok) return { ok: false, errors: [extracted.error] };
	const result = validate(extracted.value, schema);
	return result.ok
		? { ok: true, value: extracted.value }
		: { ok: false, errors: result.errors, value: extracted.value };
}

/** A short, model-facing repair instruction listing what went wrong. */
export function buildRepairMessage(
	errors: readonly string[],
	schema: unknown,
	maxErrors = 8,
): string {
	const listed = errors.slice(0, maxErrors).map((error) => `- ${error}`);
	if (errors.length > maxErrors)
		listed.push(`- …and ${errors.length - maxErrors} more`);
	return [
		"Your previous response did not satisfy the active output schema.",
		"",
		"Problems:",
		...listed,
		"",
		"Required schema:",
		"```json",
		JSON.stringify(schema, null, 2),
		"```",
		"",
		"Reply with the corrected JSON value only. No prose, no code fence, no explanation.",
	].join("\n");
}

/** Parse a JSON Schema from user-supplied text. */
export function parseSchemaText(
	text: string,
): { ok: true; schema: JsonSchema } | { ok: false; error: string } {
	const extracted = extractJson(text);
	if (!extracted.ok) return { ok: false, error: extracted.error };
	if (!isRecord(extracted.value))
		return { ok: false, error: "a JSON Schema must be a JSON object" };
	return { ok: true, schema: extracted.value };
}

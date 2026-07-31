/**
 * End-to-end tests that drive a real omp process against a scripted provider.
 *
 * Each scenario boots `e2e/mock-provider.ts`, runs `omp -p` with the extension
 * loaded, then asserts on two records: the request bodies the provider saw, and
 * the events `e2e/observer.ts` captured inside omp. That covers the parts unit
 * tests cannot — that the extension really is wired into omp's request and
 * tool-call pipeline.
 *
 *   bun run e2e/run-omp.ts
 */
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const ROOT = path.dirname(import.meta.dir);
const WORK = fs.mkdtempSync(path.join(os.tmpdir(), "omp-structured-e2e-"));
const AGENT_DIR = path.join(WORK, "agent");
// Each scenario gets its own port and its own agent dir. A server that outlives
// its scenario would otherwise keep the port and quietly serve the next one from
// the previous script, which looks exactly like a broken extension.
let nextPort = 8099;

fs.mkdirSync(AGENT_DIR, { recursive: true });

function writeAgentConfig(dir: string, port: number): void {
	fs.mkdirSync(dir, { recursive: true });
	// The provider name has to look local, or the extension leaves it alone.
	fs.writeFileSync(
		path.join(dir, "models.yml"),
		`providers:
  "llama.cpp-mock":
    baseUrl: http://127.0.0.1:${port}
    api: openai-completions
    auth: none
    models:
      - id: mock-model
        name: Mock
        api: openai-completions
        reasoning: false
        input: [text]
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }
        contextWindow: 32768
        maxTokens: 4096
`,
	);
	// Compaction off: otherwise omp "shakes" tool results into placeholders and
	// the block reason the model was given is no longer readable in the request.
	fs.writeFileSync(
		path.join(dir, "config.yml"),
		"modelRoles:\n  default: llama.cpp-mock/mock-model\ncompaction:\n  strategy: off\n",
	);
}

async function waitForServer(port: number): Promise<void> {
	for (let attempt = 0; attempt < 100; attempt += 1) {
		try {
			const response = await fetch(`http://127.0.0.1:${port}/v1/models`);
			if (response.ok) return;
		} catch {
			// not listening yet
		}
		await new Promise((resolve) => setTimeout(resolve, 100));
	}
	throw new Error(`mock provider never came up on port ${port}`);
}

async function waitForPortFree(port: number): Promise<void> {
	for (let attempt = 0; attempt < 100; attempt += 1) {
		try {
			await fetch(`http://127.0.0.1:${port}/v1/models`);
		} catch {
			return;
		}
		await new Promise((resolve) => setTimeout(resolve, 100));
	}
}

interface ScriptedTurn {
	content?: string;
	toolCalls?: Array<{ name: string; arguments?: unknown }>;
}

interface ProviderRequest {
	grammar?: string;
	response_format?: unknown;
	tool_choice?: unknown;
	tools?: Array<{ function?: { name?: string }; name?: string }>;
	messages?: Array<{ role: string; content: unknown }>;
}

interface Observed {
	requests: Array<{
		grammar?: string;
		responseFormat?: unknown;
		toolChoice?: unknown;
		toolCount: number;
		toolNames: string[];
	}>;
	attempted: string[];
	toolCalls: string[];
	toolResults: Array<{ tool: string; isError: boolean; text: string }>;
	commands: string[];
}

function toolNames(request: ProviderRequest): string[] {
	return (request.tools ?? []).map(
		(tool) => tool.function?.name ?? tool.name ?? "?",
	);
}

async function runScenario(options: {
	name: string;
	script: ScriptedTurn[];
	env?: Record<string, string>;
	args?: string[];
	prompt: string;
	profile?: Record<string, unknown>;
}): Promise<{ provider: ProviderRequest[]; observed: Observed; stdout: string }> {
	const dir = fs.mkdtempSync(path.join(WORK, `${options.name}-`));
	const agentDir = path.join(dir, "agent");
	const port = nextPort++;
	writeAgentConfig(agentDir, port);
	const scriptPath = path.join(dir, "script.json");
	const providerLog = path.join(dir, "provider.json");
	const observerLog = path.join(dir, "observer.json");
	fs.writeFileSync(scriptPath, JSON.stringify(options.script));
	if (options.profile)
		fs.writeFileSync(
			path.join(agentDir, "structured-profile.json"),
			JSON.stringify(options.profile, null, 2),
		);

	const server = spawn(
		"bun",
		[
			"run",
			path.join(ROOT, "e2e/mock-provider.ts"),
			"--port",
			String(port),
			"--script",
			scriptPath,
			"--out",
			providerLog,
		],
		{ stdio: "ignore" },
	);
	await waitForServer(port);

	const stdout = await new Promise<string>((resolve) => {
		const child = spawn(
			"omp",
			[
				"-p",
				"--no-session",
				"--no-title",
				"--auto-approve",
				// The observer loads first on purpose: omp stops dispatching
				// `tool_call` at the first handler that blocks, so a later observer
				// would never see the call the extension rejected.
				"-e",
				path.join(ROOT, "e2e/observer.ts"),
				"-e",
				path.join(ROOT, "index.ts"),
				...(options.args ?? []),
				options.prompt,
			],
			{
				cwd: dir,
				env: {
					...process.env,
					// A fresh HOME keeps ~/.omp/plugins out of the run. Without it the
					// developer's own installed copy of this extension loads alongside
					// the `-e` copy and the two fight over the same global state.
					HOME: dir,
					PI_CODING_AGENT_DIR: agentDir,
					OMP_STRUCTURED_E2E_OUT: observerLog,
					...options.env,
				},
			},
		);
		let output = "";
		child.stdout?.on("data", (data) => {
			output += String(data);
		});
		child.stderr?.on("data", (data) => {
			output += String(data);
		});
		child.on("close", () => resolve(output));
	});

	server.kill("SIGKILL");
	await waitForPortFree(port);
	const provider = fs.existsSync(providerLog)
		? (JSON.parse(fs.readFileSync(providerLog, "utf8")).requests as ProviderRequest[])
		: [];
	const observed: Observed = fs.existsSync(observerLog)
		? JSON.parse(fs.readFileSync(observerLog, "utf8"))
		: { requests: [], attempted: [], toolCalls: [], toolResults: [], commands: [] };
	return { provider, observed, stdout };
}

let failures = 0;
function check(label: string, condition: unknown, detail?: unknown): void {
	if (condition) {
		console.log(`  ok   ${label}`);
		return;
	}
	failures += 1;
	console.log(`  FAIL ${label}`);
	if (detail !== undefined)
		console.log(`       ${JSON.stringify(detail).slice(0, 600)}`);
}

// ---------------------------------------------------------------------------

console.log("\n[1] commands register and a constraint reaches the provider");
{
	const { provider, observed } = await runScenario({
		name: "constrain",
		script: [{ content: "yes" }],
		env: { OMP_CONSTRAIN: "yes-no" },
		prompt: "Is 7 a prime number? Explain at length first.",
	});
	for (const name of [
		"structured",
		"constrain",
		"constrain-off",
		"schema",
		"toolflow",
		"toolflow-auto",
	])
		check(`/${name} is registered`, observed.commands.includes(name), observed.commands);
	check("the provider saw a request", provider.length > 0);
	check(
		"the grammar reached the provider",
		provider[0]?.grammar === 'root ::= "yes" | "no"',
		provider[0]?.grammar,
	);
	check(
		"the request was forced to an answer turn",
		provider[0]?.tool_choice === "none",
		provider[0]?.tool_choice,
	);
	check(
		"the planner tool is absent",
		!toolNames(provider[0] ?? {}).includes("declare_tool_plan"),
		toolNames(provider[0] ?? {}),
	);
}

console.log("\n[2] a JSON Schema becomes response_format");
{
	const { provider } = await runScenario({
		name: "schema",
		script: [{ content: '{"pass": true, "reason": "fine"}' }],
		env: { OMP_CONSTRAIN: "verdict" },
		prompt: "Review this diff.",
	});
	const format = provider[0]?.response_format as
		| { type?: string; json_schema?: { name?: string } }
		| undefined;
	check("response_format is a json_schema", format?.type === "json_schema", format);
	check("the schema is named", format?.json_schema?.name === "verdict", format);
	check("no grammar is set alongside it", provider[0]?.grammar === undefined);
}

/** The text of every tool-role message the provider was subsequently sent. */
function toolMessageText(requests: ProviderRequest[]): string {
	return requests
		.flatMap((request) => request.messages ?? [])
		.filter((message) => message.role === "tool")
		.map((message) =>
			typeof message.content === "string"
				? message.content
				: JSON.stringify(message.content),
		)
		.join("\n");
}

console.log("\n[3] a tool flow blocks an out-of-order call");
{
	const { observed, provider } = await runScenario({
		name: "flow-soft",
		script: [
			{ toolCalls: [{ name: "edit", arguments: { path: "a.txt" } }] },
			{ toolCalls: [{ name: "read", arguments: { path: "a.txt" } }] },
			{ content: "finished" },
		],
		env: { OMP_TOOLFLOW: "read+ -> edit+" },
		prompt: "Edit a.txt",
	});
	const executed = observed.toolResults.map((result) => result.tool);
	check("the model attempted edit", observed.attempted.includes("edit"), observed.attempted);
	check("edit never executed", !executed.includes("edit"), executed);
	const feedback = toolMessageText(provider);
	check(
		"the model was told which step is pending",
		/tool flow step 1\/2 requires read\+/.test(feedback),
		feedback.slice(0, 300),
	);
	check("read was allowed to run", executed.includes("read"), executed);
}

console.log("\n[4] a forbidden tool is always blocked");
{
	const { observed, provider } = await runScenario({
		name: "flow-forbid",
		script: [
			{ toolCalls: [{ name: "bash", arguments: { command: "ls" } }] },
			{ content: "finished" },
		],
		env: { OMP_TOOLFLOW: "read* -> !bash" },
		prompt: "List the files",
	});
	check("the model attempted bash", observed.attempted.includes("bash"), observed.attempted);
	check(
		"bash never executed",
		!observed.toolResults.some((result) => result.tool === "bash"),
		observed.toolResults,
	);
	check(
		"the reason says forbidden",
		/is forbidden by the active tool flow/.test(toolMessageText(provider)),
		toolMessageText(provider).slice(0, 300),
	);
}

console.log("\n[5] hard mode removes disallowed tools from the schema");
{
	const { provider } = await runScenario({
		name: "flow-hard",
		script: [
			{ toolCalls: [{ name: "read", arguments: { path: "a.txt" } }] },
			{ content: "finished" },
		],
		env: {
			OMP_TOOLFLOW: "read+ -> edit+",
			OMP_TOOLFLOW_HARD: "1",
			OMP_TOOLFLOW_MODE: "exclusive",
		},
		args: ["--tools", "read,edit,bash"],
		prompt: "Read a.txt then edit it",
	});
	const first = toolNames(provider[0] ?? {});
	check("the first request offers read", first.includes("read"), first);
	check("the first request hides edit", !first.includes("edit"), first);
	check(
		"exclusive mode also hides the unlisted bash",
		!first.includes("bash"),
		first,
	);
	const second = toolNames(provider[1] ?? {});
	check("edit appears once read has run", second.includes("edit"), second);
}

console.log("\n[6] the model plans its own order and is held to it");
{
	const { provider, observed } = await runScenario({
		name: "flow-auto",
		script: [
			{
				toolCalls: [
					{
						name: "declare_tool_plan",
						arguments: {
							steps: [
								{ tools: ["read"], repeat: "one_or_more" },
								{ tools: ["edit"], repeat: "one_or_more" },
							],
							reason: "Look before editing.",
						},
					},
				],
			},
			{ toolCalls: [{ name: "edit", arguments: { path: "a.txt" } }] },
			{ toolCalls: [{ name: "read", arguments: { path: "a.txt" } }] },
			{ content: "finished" },
		],
		profile: {
			constraint: { enabled: false, spec: { kind: "off" } },
			flow: {
				enabled: true,
				source: "",
				mode: "order",
				onComplete: "free",
				hard: false,
				auto: true,
				includeRationale: true,
				keep: [],
			},
		},
		prompt: "Fix the bug in a.txt",
	});
	const first = provider[0] ?? {};
	check(
		"the planning request offers only the planner",
		JSON.stringify(toolNames(first)) === JSON.stringify(["declare_tool_plan"]),
		toolNames(first),
	);
	check("the planner call is forced", first.tool_choice === "required", first.tool_choice);
	const envelope = first.messages?.at(-1)?.content;
	check(
		"the task is passed as inert data",
		typeof envelope === "string" && envelope.includes("<task_json>"),
		String(envelope).slice(0, 160),
	);
	const plan = observed.toolResults.find(
		(result) => result.tool === "declare_tool_plan",
	);
	check(
		"the plan was accepted",
		/TOOL_PLAN_ACCEPTED: read\+ -> edit\+/.test(plan?.text ?? ""),
		plan?.text,
	);
	check(
		"the answer request has the real tools back",
		toolNames(provider[1] ?? {}).includes("read"),
		toolNames(provider[1] ?? {}),
	);
	check(
		"the model's own plan blocked its out-of-order edit",
		observed.attempted.includes("edit") &&
			!observed.toolResults.some((result) => result.tool === "edit"),
		{ attempted: observed.attempted, results: observed.toolResults },
	);
	check(
		"the enforced order came from the plan, not a preset",
		/tool flow step 1\/2 requires read\+/.test(toolMessageText(provider)),
		toolMessageText(provider).slice(0, 300),
	);
}

console.log("\n[7] a schema violation is repaired once, then let go");
{
	// The mock ignores the grammar, so this is what a provider that silently
	// drops `response_format` looks like from omp's side.
	const { provider } = await runScenario({
		name: "repair",
		script: [
			{ content: '{"pass": "definitely"}' },
			{ content: '{"pass": "still wrong"}' },
			{ content: '{"pass": "and again"}' },
		],
		env: { OMP_CONSTRAIN: "verdict" },
		prompt: "Review this diff.",
	});
	const repairs = provider
		.flatMap((request) => request.messages ?? [])
		.map((message) =>
			typeof message.content === "string"
				? message.content
				: JSON.stringify(message.content),
		)
		.filter((text) => text.includes("did not satisfy the active output schema"));
	check("exactly one repair was requested", repairs.length === 1, repairs.length);
	check(
		"the repair names the offending field",
		/pass: expected boolean/.test(repairs[0] ?? ""),
		(repairs[0] ?? "").slice(0, 300),
	);
	check(
		"the repair turn is still constrained",
		(provider[1]?.response_format as { type?: string } | undefined)?.type ===
			"json_schema",
		provider[1]?.response_format,
	);
	check(
		"it gives up instead of looping",
		provider.length === 2,
		provider.length,
	);
}

console.log("\n[8] with no configuration nothing is stamped");
{
	const { provider } = await runScenario({
		name: "inert",
		script: [{ content: "hello" }],
		prompt: "Say hello",
	});
	check("no grammar", provider[0]?.grammar === undefined, provider[0]?.grammar);
	check(
		"no response_format",
		provider[0]?.response_format === undefined,
		provider[0]?.response_format,
	);
	check(
		"tool_choice untouched",
		provider[0]?.tool_choice !== "none",
		provider[0]?.tool_choice,
	);
}

console.log(failures === 0 ? "\nall e2e checks passed" : `\n${failures} e2e check(s) failed`);
fs.rmSync(WORK, { recursive: true, force: true });
process.exit(failures === 0 ? 0 : 1);

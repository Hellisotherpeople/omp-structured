/**
 * Test-only companion extension.
 *
 * Records what omp-structured did to each outgoing provider request, plus every
 * tool call the agent attempted, into $OMP_STRUCTURED_E2E_OUT as JSON.
 * Load it after the extension under test:
 *
 *   omp -p -e ./index.ts -e ./e2e/observer.ts "..."
 */
import fs from "node:fs";

const OUT = process.env.OMP_STRUCTURED_E2E_OUT ?? "/tmp/omp-structured-e2e.json";

interface Record_ {
	requests: Array<{
		grammar?: string;
		responseFormat?: unknown;
		toolChoice?: unknown;
		toolCount: number;
		toolNames: string[];
		maxTokens?: unknown;
	}>;
	/** Calls the model attempted, whether or not they were allowed to run. */
	attempted: string[];
	/** Calls that actually started executing. */
	toolCalls: string[];
	toolResults: Array<{ tool: string; isError: boolean; text: string }>;
	commands: string[];
}

const record: Record_ = {
	requests: [],
	attempted: [],
	toolCalls: [],
	toolResults: [],
	commands: [],
};

function flush(): void {
	try {
		fs.writeFileSync(OUT, JSON.stringify(record, null, 2));
	} catch {
		/* best effort */
	}
}

export default function (pi: any): void {
	pi.on("session_start", () => {
		record.commands = pi
			.getCommands()
			.map((command: { name: string }) => command.name);
		flush();
	});

	pi.on("before_provider_request", (event: { payload: unknown }) => {
		const body = event.payload as Record<string, any> | undefined;
		if (!body) return;
		const tools = Array.isArray(body.tools) ? body.tools : [];
		record.requests.push({
			grammar: typeof body.grammar === "string" ? body.grammar : undefined,
			responseFormat: body.response_format,
			toolChoice: body.tool_choice,
			toolCount: tools.length,
			toolNames: tools.map(
				(tool: any) => tool?.function?.name ?? tool?.name ?? "?",
			),
			maxTokens: body.max_completion_tokens ?? body.max_tokens,
		});
		flush();
	});

	pi.on("tool_call", (event: { toolName: string }) => {
		record.attempted.push(event.toolName);
		flush();
	});

	pi.on("tool_execution_start", (event: { toolName: string }) => {
		record.toolCalls.push(event.toolName);
		flush();
	});

	pi.on(
		"tool_result",
		(event: { toolName: string; isError: boolean; content: unknown }) => {
			const content = Array.isArray(event.content) ? event.content : [];
			record.toolResults.push({
				tool: event.toolName,
				isError: Boolean(event.isError),
				text: content
					.map((part: any) => (typeof part?.text === "string" ? part.text : ""))
					.join(" ")
					.slice(0, 400),
			});
			flush();
		},
	);

	pi.on("agent_end", () => flush());
	pi.on("session_shutdown", () => flush());
}

/**
 * Minimal scripted OpenAI-compatible server for end-to-end tests.
 *
 * Replays a fixed list of assistant turns so a whole agent run is
 * deterministic, and records every request body it received. That makes it
 * possible to assert on what omp-structured actually put on the wire — the
 * grammar, the tool list, `tool_choice` — without waiting on a real model.
 *
 *   bun run e2e/mock-provider.ts --port 8099 --script scenario.json --out log.json
 */
interface ScriptedTurn {
	content?: string;
	toolCalls?: Array<{ name: string; arguments?: unknown }>;
}

function flag(name: string, fallback: string): string {
	const index = process.argv.indexOf(`--${name}`);
	return index > -1 ? process.argv[index + 1] : fallback;
}

const PORT = Number(flag("port", "8099"));
const SCRIPT_PATH = flag("script", "");
const OUT_PATH = flag("out", "/tmp/omp-structured-mock.json");

const script: ScriptedTurn[] = SCRIPT_PATH
	? JSON.parse(await Bun.file(SCRIPT_PATH).text())
	: [];
const requests: unknown[] = [];
let turn = 0;

async function persist(): Promise<void> {
	await Bun.write(OUT_PATH, JSON.stringify({ requests }, null, 2));
}

function chunk(delta: unknown, finish: string | null): string {
	return `data: ${JSON.stringify({
		id: "chatcmpl-mock",
		object: "chat.completion.chunk",
		created: 0,
		model: "mock-model",
		choices: [{ index: 0, delta, finish_reason: finish }],
	})}\n\n`;
}

function stream(next: ScriptedTurn): Response {
	const parts: string[] = [chunk({ role: "assistant", content: "" }, null)];
	if (next.toolCalls?.length) {
		next.toolCalls.forEach((call, index) => {
			parts.push(
				chunk(
					{
						tool_calls: [
							{
								index,
								id: `call_${turn}_${index}`,
								type: "function",
								function: {
									name: call.name,
									arguments: JSON.stringify(call.arguments ?? {}),
								},
							},
						],
					},
					null,
				),
			);
		});
		parts.push(chunk({}, "tool_calls"));
	} else {
		parts.push(chunk({ content: next.content ?? "done" }, null));
		parts.push(chunk({}, "stop"));
	}
	parts.push(
		`data: ${JSON.stringify({
			id: "chatcmpl-mock",
			object: "chat.completion.chunk",
			created: 0,
			model: "mock-model",
			choices: [],
			usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
		})}\n\n`,
	);
	parts.push("data: [DONE]\n\n");
	return new Response(parts.join(""), {
		headers: {
			"Content-Type": "text/event-stream",
			"Cache-Control": "no-cache",
			Connection: "keep-alive",
		},
	});
}

Bun.serve({
	port: PORT,
	hostname: "127.0.0.1",
	async fetch(request) {
		const url = new URL(request.url);
		if (url.pathname.endsWith("/models"))
			return Response.json({
				object: "list",
				data: [{ id: "mock-model", object: "model", owned_by: "mock" }],
			});
		if (!url.pathname.endsWith("/chat/completions"))
			return new Response("not found", { status: 404 });

		const body = await request.json();
		requests.push(body);
		await persist();
		const next = script[turn] ?? { content: "done" };
		turn += 1;
		return stream(next);
	},
});

console.log(`mock provider listening on http://127.0.0.1:${PORT}`);

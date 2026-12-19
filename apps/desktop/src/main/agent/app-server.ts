import { app } from 'electron';
import { APP_TOOLS, APP_TOOLS_GUIDE } from './app-tools';
import { ToolServer } from './mcp-server';

let server: ToolServer | null = null;

/** The MCP server for TrainLoss's app tools, started on the first CLI turn that needs it. */
export function appToolServer(): ToolServer {
  server ??= new ToolServer(() => APP_TOOLS, {
    name: 'trainloss',
    title: 'TrainLoss',
    version: app.getVersion(),
    instructions: APP_TOOLS_GUIDE,
  });
  return server;
}

/** The app tools that only read, which the CLIs may run without asking. */
export function readOnlyAppTools(): string[] {
  return APP_TOOLS.filter((tool) => !tool.needsApproval).map((tool) => tool.name);
}

export async function stopAppToolServer(): Promise<void> {
  const running = server;
  server = null;
  await running?.close();
}

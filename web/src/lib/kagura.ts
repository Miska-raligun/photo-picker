export function kaguraConfig(command: string, folder: string) {
  const root = folder.trim();
  return JSON.stringify({ mcpServers: { photopick: {
    command, args: ["mcp", "--kagura"],
    ...(root ? { env: { PHOTO_PICK_MCP_ROOTS: root } } : {}),
    wake: true, lazy: false, timeout: 180,
  } } }, null, 2);
}

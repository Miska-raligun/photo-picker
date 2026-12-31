import { expect, test } from "vitest";
import { kaguraConfig } from "./kagura";

test("Kagura can wake without granting album access", () => {
  const exe = String.raw`D:\My Apps\相册\photo-pick-server.exe`;
  expect(JSON.parse(kaguraConfig(exe, " ")).mcpServers.photopick).toEqual({
    command: exe, args: ["mcp", "--kagura"], wake: true, lazy: false, timeout: 180,
  });
});

test("only grant the explicitly entered folder", () => {
  expect(JSON.parse(kaguraConfig("exe", " D:/照片 ")).mcpServers.photopick.env)
    .toEqual({ PHOTO_PICK_MCP_ROOTS: "D:/照片" });
});

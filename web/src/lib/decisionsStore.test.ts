import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Verdict } from "./types";

// The store talks to the server through `api`; stand in for it with a fake
// that records every PUT and lets the test decide when GET resolves.
const calls: Record<string, Verdict | null>[] = [];
let resolveGet: (v: Record<string, Verdict>) => void = () => {};
let failNextPut: number | null = null;

vi.mock("./api", () => {
  class ApiError extends Error {
    status: number;
    constructor(status: number, message: string) {
      super(message);
      this.status = status;
    }
  }
  return {
    ApiError,
    api: {
      getDecisions: () => new Promise((r) => (resolveGet = r)),
      putDecisions: async (_run: string, set: Record<string, Verdict | null>) => {
        calls.push(set);
        if (failNextPut !== null) {
          const status = failNextPut;
          failNextPut = null;
          throw new ApiError(status, "boom");
        }
        return {};
      },
    },
  };
});

const { decisionStore } = await import("./decisionsStore");

const flush = () => new Promise((r) => setTimeout(r, 0));
let run = 0;

describe("decisionStore", () => {
  let id: string;
  beforeEach(() => {
    calls.length = 0;
    failNextPut = null;
    id = `run-${run++}`;
  });

  it("keeps edits made while loading and sends them after the load", async () => {
    decisionStore.ensureLoaded(id, []);
    decisionStore.set(id, { a: "keep" });
    expect(decisionStore.get(id).decisions.get("a")).toBe("keep");
    expect(calls).toEqual([]);
    resolveGet({ a: "drop", b: "drop" });
    await flush();
    const d = decisionStore.get(id).decisions;
    expect(d.get("a")).toBe("keep");
    expect(d.get("b")).toBe("drop");
    expect(calls).toEqual([{ a: "keep" }]);
  });

  it("undo and redo restore earlier states and are sent to the server", async () => {
    decisionStore.ensureLoaded(id, []);
    resolveGet({});
    await flush();
    decisionStore.set(id, { a: "keep", b: "drop" });
    await flush();
    decisionStore.set(id, { a: "drop" });
    await flush();
    expect(decisionStore.get(id).canUndo).toBe(true);

    expect(decisionStore.undo(id)?.length).toBe(1);
    await flush();
    expect(decisionStore.get(id).decisions.get("a")).toBe("keep");
    decisionStore.undo(id);
    await flush();
    expect(decisionStore.get(id).decisions.size).toBe(0);
    expect(decisionStore.undo(id)).toBeNull();

    decisionStore.redo(id);
    await flush();
    expect(decisionStore.get(id).decisions.get("b")).toBe("drop");
    expect(calls.at(-1)).toEqual({ a: "keep", b: "drop" });
    expect(calls.at(-2)).toEqual({ a: null, b: null });
  });

  it("a new edit clears the redo history; no-op edits record nothing", async () => {
    decisionStore.ensureLoaded(id, []);
    resolveGet({});
    await flush();
    decisionStore.set(id, { a: "keep" });
    decisionStore.undo(id);
    expect(decisionStore.get(id).canRedo).toBe(true);
    decisionStore.set(id, { b: "drop" });
    expect(decisionStore.get(id).canRedo).toBe(false);
    decisionStore.set(id, { b: "drop" });
    decisionStore.undo(id);
    expect(decisionStore.get(id).decisions.size).toBe(0);
  });

  it("keeps a failed save and retries it with the next change", async () => {
    decisionStore.ensureLoaded(id, []);
    resolveGet({});
    await flush();
    failNextPut = 500;
    decisionStore.set(id, { a: "keep" });
    await flush();
    expect(decisionStore.get(id).status).toBe("error");
    decisionStore.retry(id);
    await flush();
    expect(decisionStore.get(id).status).toBe("ready");
    expect(calls.at(-1)).toEqual({ a: "keep" });
  });

  it("forgetting deleted photos drops their decisions and history", async () => {
    decisionStore.ensureLoaded(id, []);
    resolveGet({});
    await flush();
    decisionStore.set(id, { a: "drop" });
    decisionStore.forget(id, ["a"]);
    expect(decisionStore.get(id).decisions.has("a")).toBe(false);
    expect(decisionStore.undo(id)).toBeNull();
  });
});

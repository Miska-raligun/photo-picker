import { useEffect, useState } from "react";
import { MessageCircle } from "lucide-react";
import { api, type Bridge } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { Button } from "./ui/button";
import { toast } from "sonner";

export function useBridge() {
  const [state, setState] = useState<Bridge>();
  useEffect(() => {
    let stopped = false;
    let timer = 0;
    async function update() {
      const next = await api.bridge().catch(() => undefined);
      if (stopped) return;
      setState(next);
      timer = window.setTimeout(update, next?.online ? 3000 : 8000);
    }
    void update();
    return () => { stopped = true; clearTimeout(timer); };
  }, []);
  return state;
}

export function Companion({ run, bridge }: { run: string; bridge?: Bridge }) {
  const { lang } = useI18n();
  const zh = lang === "zh";
  const [busy, setBusy] = useState(false);
  const event = bridge?.events.find(e => e.run === run);
  const pending = event && !event.reply;
  const label = event?.opened ? (zh ? "神乐已读" : "Read")
    : event?.sent ? (zh ? "已发送" : "Sent")
    : (zh ? "等待发送" : "Queued") + (bridge?.cooldown ? " · " + bridge.cooldown + "s" : "");
  async function ask() {
    if (!bridge?.online) {
      toast.info(zh ? "请先在 Kagura 中启动 PhotoPick MCP（mcp --kagura）" : "Start PhotoPick MCP in Kagura with mcp --kagura.");
      return;
    }
    setBusy(true);
    try {
      await api.askKagura(run);
      toast.success(zh ? "已排队，等待神乐点评" : "Queued for Kagura");
    } catch (e) {
      toast.error(String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="flex flex-1 items-center gap-3 flex-wrap min-w-0 text-sm">
      <Button size="sm" variant="secondary" disabled={busy || !!pending}
        title={zh ? "仅分享统计和评分，不传原图。可能产生模型费用。" : "Only shares numbers. Model charges may apply."}
        onClick={e => { e.stopPropagation(); void ask(); }}>
        <MessageCircle className="size-4" />
        {pending ? label : zh ? "请神乐点评" : "Ask Kagura"}
      </Button>
      {event?.reply && <span className="rounded-xl px-3 py-2 bg-muted break-all">{event.reply}</span>}
    </div>
  );
}

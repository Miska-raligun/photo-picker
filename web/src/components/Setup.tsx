import { useEffect, useState } from "react";
import { toast } from "sonner";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { kaguraConfig } from "@/lib/kagura";
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from "./ui/dialog";
import { Button } from "./ui/button";
import { Input } from "./ui/input";

export function Setup({ online }: { online?: boolean }) {
  const { lang } = useI18n();
  const zh = lang === "zh";
  const [panel, setPanel] = useState<"models" | "kagura" | null>(null);
  const [folder, setFolder] = useState("");
  const [exe, setExe] = useState((window as Window & { photoPickExe?: string }).photoPickExe ?? "");
  const [models, setModels] = useState<Awaited<ReturnType<typeof api.modelStatus>>>();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const ready = models?.clip && models.face;
  const config = kaguraConfig(exe.trim(), folder);
  const title = online ? (zh ? "神乐在线" : "Kagura online") : (zh ? "连接神乐" : "Connect Kagura");
  const manage = zh ? "模型管理" : "Models";

  useEffect(() => {
    const connect = () => setPanel("kagura");
    window.addEventListener("photopick-connect", connect);
    return () => window.removeEventListener("photopick-connect", connect);
  }, []);

  async function check(install: boolean) {
    setPanel("models");
    if (busy) return;
    setFailed(false);
    setBusy(true);
    try {
      const result = await (install ? api.installModels() : api.modelStatus());
      setModels(result);
      setFailed(install && !(result?.clip && result.face));
    } catch {
      setFailed(true);
    } finally {
      setBusy(false);
    }
  }

  async function copy(entryOnly: boolean) {
    try {
      const text = entryOnly ? JSON.stringify(JSON.parse(config).mcpServers, null, 2).slice(1, -1).trim() : config;
      await navigator.clipboard.writeText(text);
      toast.success(zh ? "已复制，请在 Kagura 中合并配置" : "Copied. Merge into Kagura.");
    } catch {
      toast.info(zh ? "请选中下方配置手动复制" : "Select and copy the configuration below.");
    }
  }

  return <>
    <div className="club-setup">
      <button className="bridge-indicator" data-online={!!online} onClick={() => setPanel("kagura")}>{title} ›</button>
      <button onClick={() => void check(false)}>{manage} {busy ? "…" : "›"}</button>
    </div>
    <Dialog open={!!panel} onOpenChange={open => { if (!open) setPanel(null); }}>
      <DialogContent className="max-h-[85vh] overflow-y-auto text-sm sm:max-w-xl">
        {panel === "kagura" ? <>
          <DialogHeader>
            <DialogTitle>{title}</DialogTitle>
            <DialogDescription>{online
              ? zh ? "已检测到 MCP 心跳。完成选片后，点「请神乐点评」试试。" : "MCP heartbeat detected. Try Ask Kagura after a scan."
              : zh ? "请在同一台电脑、同一用户下运行 Kagura 和 PhotoPick。" : "Run Kagura and PhotoPick under the same local account."}</DialogDescription>
          </DialogHeader>
          <label className="grid gap-1">{zh ? "① 确认 PhotoPick 程序路径" : "1. Check PhotoPick executable"}
            <Input value={exe} onChange={e => setExe(e.target.value)} placeholder="C:/…/photo-pick-server.exe" />
          </label>
          <label className="grid gap-1">{zh ? "授权评分的相册（可选）" : "Album for scoring (optional)"}
            <Input value={folder} onChange={e => setFolder(e.target.value)} placeholder="D:/Photos/Travel" />
            <span className="text-muted-foreground">{zh ? "留空只分享选片统计和评分。填写后神乐可调用 score_photos 对目录内照片打分，请只填需要的相册。" : "Leave blank for summaries only. A folder grants score_photos access to photos inside it."}</span>
          </label>
          <p>{zh ? "② 打开 Kagura 管理台 → 扩展 / MCP → MCP 服务器 → mcp.json。已有 THR 等服务时，把新条目放在 mcpServers 内，与其他条目用逗号分隔。" : "2. Open Kagura → Extensions / MCP. Merge only photopick into mcpServers in mcp.json if other servers exist."}</p>
          <textarea readOnly aria-label="mcp.json" value={config} onFocus={e => e.target.select()} className="h-32 w-full rounded-lg bg-muted p-2 font-mono text-xs" />
          <div className="flex flex-wrap gap-2">
            <Button disabled={!exe.trim()} onClick={() => copy(true)}>{zh ? "仅复制 photopick 条目" : "Copy entry only"}</Button>
            <Button variant="outline" disabled={!exe.trim()} onClick={() => copy(false)}>{zh ? "复制完整配置（首次使用）" : "Copy full config (first use)"}</Button>
          </div>
          <p>{zh ? "③ 点「保存并连接」，等待约 10 秒，在线时指示灯会变绿。仍未连接？检查 Kagura 中 photopick 的启动错误，确认程序路径正确、服务已启用，再重载 MCP。" : "3. Save and wait about 10 seconds for green. If offline, check the photopick startup error, executable and enabled state, then reload MCP."}</p>
        </> : <>
          <DialogHeader>
            <DialogTitle>{manage}</DialogTitle>
            <DialogDescription>{zh ? "Lite 和完整版共用同一程序。只下载缺失或校验失败的模型，不上传照片。" : "Lite uses the same app. Only missing or corrupt models are downloaded. Photos stay local."}</DialogDescription>
          </DialogHeader>
          {models && [["CLIP · 85 MiB", models.clip], ["YuNet + OCEC · 0.7 MiB", models.face]].map(([name, ok]) =>
            <div key={String(name)} className="flex justify-between rounded-lg bg-muted p-3">{name}<b>{ok ? zh ? "已就绪" : "Ready" : zh ? "待补齐" : "Missing"}</b></div>)}
          {models === null && <p>{zh ? "此版本未启用 ONNX。" : "ONNX is disabled in this build."}</p>}
          {failed && <p role="alert">{zh ? "未能完成，请检查网络和磁盘空间后重试。也可退出程序，用同版本 Models 安装包覆盖安装。" : "Check network and disk space, then retry. Or exit and install the matching Models bundle."}</p>}
          <Button disabled={busy || !!ready || models === null} onClick={() => void check(!!models)}>
            {busy ? zh ? "处理中，请保持程序运行…" : "Working… Keep the app open" : ready ? zh ? "模型已齐全" : "All ready" : !models ? zh ? "重新检查" : "Retry" : zh ? "补齐并校验模型" : "Install and verify missing models"}
          </Button>
        </>}
      </DialogContent>
    </Dialog>
  </>;
}

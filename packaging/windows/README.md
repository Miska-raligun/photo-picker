# PhotoPick 0.16 · Windows 10/11 x64

从 Windows desktop 构建或正式 Release 选择一个安装包。解压后运行其中的 EXE。未做代码签名，可用 PowerShell Get-FileHash 核对同名 SHA256。

- Lite 使用系统 WebView2，首次需要时下载 CLIP（约 85 MiB）和人脸、眼睛模型（合计约 0.7 MiB）。新建任务可选择仅使用已有模型。模型不齐时部分评分退回启发式，可能没有构图分组。
- Models 版包含三个模型。两个版本在缺少 WebView2 Runtime 的系统上都需要联网安装它。无网机器请事先安装 WebView2 Runtime。
- 默认模型缓存为 %LOCALAPPDATA%/photo-pick/models，桌面与 MCP 共享。校验失败的文件不参与推理。旧安装目录中的 models 也会被识别。若设置 PHOTO_PICK_MODELS_DIR 则仅使用指定目录。
- 从 0.15 首次升级请先退出 PhotoPick 和 MCP，再覆盖安装到原目录。旧 .NET 文件可能残留，不会被新版本加载。若要彻底清理，先备份安装目录中的 models，再卸载旧版并安装 Lite，将模型放在上述缓存目录。请保留用户数据。
- 快捷方式运行 photo-pick-server.exe，桌面窗口和本机服务共用一个 Rust 进程，使用 127.0.0.1:27777。MCP 命令、端口、用户数据和 Kagura 配置不变。请在导出和删除结束后关闭窗口。

## 更新和恢复

在桌面右上角点击「检查更新」，查看目标版本、包类型与传输量，再决定是否下载。不会在后台自动更新。仅检查 Miska-raligun/photo-picker 的最新正式 GitHub Release，CI 测试包不会触发升级。按本机 EXE 的 SHA-256 选择匹配的增量包；如不匹配或增量更大，显示完整程序包。两者均不含模型。下载或校验失败不会静默改下其他包。

检查时信任 GitHub HTTPS 及该仓库的发布权限，校验 Release 元数据中的包摘要和还原后的程序摘要。没有独立的发行者签名。安装目录需可写。更新成功后手动重启桌面和 MCP；旧进程不会中断。若新版启动异常，退出所有进程，将安装目录中的新版 EXE 临时移走，再把对应 PhotoPick-backup-*.exe 改回 photo-pick-server.exe。确认正常后可自行删除不再需要的备份。

增量仅替换主程序，系统卸载面板的版本号仍为上次安装包版本。以窗口显示为准。若将来需要更新外部 DLL 或安装配置，应发布新安装包并停止提供不兼容的程序补丁。

## 构建和发布

使用干净检出、Rust stable MSVC、VS Build Tools、Node 22、pnpm 10、Python 3、PowerShell 7 和 Inno Setup 6。按 .github/workflows/windows-desktop.yml 构建。仅在无旧安装的隔离环境执行 build.ps1 -SmokeTest，它会安装、启动、关闭、覆盖安装、测试 MCP 并卸载。正式发布前保证 vX.Y.Z 与 Cargo.toml 的版本一致。

packaging/windows/delta.py 从上一正式版的 full 包恢复基准，再生成本版 full 和可选的差分 .ppk，逐字节回读验证。首版没有可用基准时只生成 full。release.yml 在构建和测试通过后上传这些包与两种安装程序。不要手动运行 .ppk。

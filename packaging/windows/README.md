# PhotoPick Desktop · Windows 10/11 x64

从 Windows desktop 工作流的成功构建下载 PhotoPick-Windows-x64，解压并运行 PhotoPick-Setup-*-x64.exe。
可用 PowerShell 的 Get-FileHash 与压缩包内的 SHA256 文件核对。测试安装包未做代码签名。
安装到当前用户目录，支持开始菜单、桌面快捷方式、系统设置中卸载。
已包含 .NET 和三个 ONNX 模型。若系统缺少 Edge WebView2 Runtime，安装器需要联网补装。

桌面窗口使用固定的本机地址 127.0.0.1:27777 以保留界面偏好。启动失败请检查端口占用。
请等待导出或删除完成再退出。退出后本机服务随窗口停止。卸载保留用户数据及扫描历史。
新版按任务保存报告，旧版本已覆盖的报告无法恢复。首次扫描会刷新旧特征缓存。
缺少哈希的旧记录无法执行删除，请重新扫描原目录。

## Build on Windows x64

Use the repository root in PowerShell 7 with Rust stable (MSVC), VS Build Tools,
Node 22, pnpm 10, Git Bash, .NET 8 SDK or later and Inno Setup 6.
Use a clean checkout. The CI job removes the Linux-only .cargo/config.toml
before enabling onnx-download. Follow .github/workflows/windows-desktop.yml
to stage the server, licenses and verified models. Then run
`./packaging/windows/build.ps1 -SmokeTest` in an isolated Windows account.
The smoke check installs, starts the window, checks React and API access,
closes it, verifies service exit and uninstalls the temporary installation.
Do not run that check on an account with an existing installation.

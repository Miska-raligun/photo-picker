# PhotoPick 和 Kagura

使用 0.15.0 或更高版本的 Windows 安装包。同一 Windows 用户下，桌面和 MCP 通过本机 SQLite 交换短期摘要。无需向 PhotoPick 提供模型 API Key。

## Lite 补齐模型

0.16.1 起，首页点「模型管理 → 补齐并校验模型」。会检查用户缓存和随程序安装的模型，只下载缺失或校验失败的文件。下载失败可重试，已通过校验的模型会保留。程序更新与模型安装互相独立。

0.16.0 用户可按默认预设开始一次新的选片任务，按需下载模型。无法直连下载源时，退出 PhotoPick、停止相关 MCP 进程后，将同版本 Models 安装到 Lite 原目录，无需先卸载。

## 接入 Kagura

0.16.1 起，点击首页「连接神乐」可自动获取桌面程序路径。在 Kagura 管理台「扩展 / MCP」中合并配置并保存。只需选片点评时留空相册授权。需要直接评分时填写具体相册的绝对路径。看到「神乐在线」后可在已完成的任务中请求点评。

将下列条目合入 Kagura 数据目录的 mcp.json，保留原有服务器。将用户名和相册路径换成实际路径。在 PowerShell 输入 `Join-Path $env:LOCALAPPDATA 'Programs/PhotoPick/photo-pick-server.exe'` 可查看默认路径。重载 MCP，打开 PhotoPick，等待几秒钟。绿色「神乐在线」仅表示桥接心跳正常。

```json
{
  "mcpServers": {
    "photopick": {
      "command": "C:/Users/YOUR_NAME/AppData/Local/Programs/PhotoPick/photo-pick-server.exe",
      "args": ["mcp", "--kagura"],
      "env": { "PHOTO_PICK_MCP_ROOTS": "D:/Photos;E:/Travel" },
      "wake": true,
      "lazy": false,
      "timeout": 180
    }
  }
}
```

- 在已完成任务点「请神乐点评」，或新建任务时勾选「本次选完后请神乐点评」。默认不主动唤醒。自动通知只对应这一次成功扫描，可能触发 Kagura 的模型费用。
- 通知包含随机 ID。get_photo_context 读取扫描时的数量、至多五组的首选样本评分。不会提供像素、文件名、路径、EXIF、备注或人工修改。companion_say 允许读取后回复一次，最多 100 字。文字暂时显示在对应任务下。语音由 Kagura 的最终回复和投递设置决定。
- 每 3 秒检查队列。两次通知最少间隔 125 秒，等待发送超过 30 分钟或发送超过 5 分钟，在下次访问时清除。关闭窗口不取消已排队任务。写入管道不代表 Kagura 已收到，失败不自动重发。
- 想让神乐直接打分，可说「用 photopick 的 score_photos 分析 D:/Photos/A.jpg 和 D:/Photos/B.jpg，解释同组照片的技术差异」。仅需完成提示时可不配置 PHOTO_PICK_MCP_ROOTS，此时独立文件评分被禁用。

## 其他 Agent

任何支持 stdio MCP 的本机客户端可使用上面的 command 和 env，把 args 改为 ["mcp"]，移除 wake 和 lazy。普通模式只暴露 score_photos，无需启动桌面，也不唤醒 Kagura。使用安装目录中的模型。Windows 用分号分隔授权目录，Unix 用冒号。只授权需要的相册，不要授权整个磁盘。

仅支持 HTTP 的本机客户端可使用 PowerShell 启动独立服务，命令行进程必须保持运行。

```powershell
$env:PHOTO_PICK_MCP_ROOTS = 'D:/Photos'
$env:PHOTO_PICK_MCP_TOKEN = [guid]::NewGuid().ToString('N')
& "$env:LOCALAPPDATA/Programs/PhotoPick/photo-pick-server.exe" mcp --http
```

客户端使用 http://127.0.0.1:47832/mcp，设置 Authorization 为 Bearer 加空格和相同令牌。支持无状态 POST JSON 响应，不提供 SSE 或浏览器跨域访问。HTTP 模式不支持 Kagura 主动通知。

## 评分结果

工具参数示例 `{"paths":["D:/Photos/A.jpg","D:/Photos/B.jpg"]}`。每次 1 至 32 个不重复的本机绝对路径，支持 PhotoPick 可识别的 JPEG、RAW。输出按输入顺序排列，index 从 0 开始。不能读取授权目录外的文件，无导出、删除、修改原片工具。文件路径作为调用参数会被调用方看到，分数也可能进入客户端的模型上下文。

score、technical、aesthetic、composition 为 0 至 1 分值。burst_technical 为连拍内的曝光、白平衡、相对锐度和噪声等分项。只比较相同 profile 和同组的照片，burst 按 burst 编号比较，composition 按 group 编号比较。独立调用使用默认配置，单张照片的相对锐度为中性值。模型缺失可能触发下载或回退。skipped 或 unscored 不等于废片。

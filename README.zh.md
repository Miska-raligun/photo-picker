# photo-pick

**拍了一下午 800 张，挑片挑到凌晨？** photo-pick 在本地帮你挑出值得留的那些——照片一张都不上传，没有云端，没有遥测。

[English](README.md)

![photo-pick 主页](docs/screenshots/photopick-home.jpg)

![挑选结果：24 张进，留 16 张，淘汰 8 张](docs/screenshots/photopick-run.jpg)

## 下载

最新版 [v0.16.1](https://github.com/Miska-raligun/photo-picker/releases/tag/v0.16.1)：Windows 安装包（`PhotoPick-Lite-0.16.1-x64.exe` / `PhotoPick-Models-0.16.1-x64.exe`），以及 Linux、macOS（Apple 芯片）压缩包，都在 [Releases](https://github.com/Miska-raligun/photo-picker/releases) 页，每个文件附 `.sha256` 校验文件。

## 它做什么

- **两阶段挑选**：先把连拍的近重复照片分组，每组按锐度、曝光、睁眼情况选出最优；再按构图相似度重组，用美学+人脸权重选出最终保留集
- **键盘优先的复核页**：整屏过图，P/X 保留或淘汰，C 并排对比 2–4 张同步缩放
- **和 Lightroom 衔接**：导出 XMP 星级（★1–4 按美学分排名），回 Lightroom / Capture One 按星筛选
- **风格提取**：给几张你喜欢的成片，生成 Lightroom 预设（.xmp）或 3D LUT（.cube）
- **可选 VLM 点评**：用自己的 API Key 让视觉模型给一组照片排名并说明理由
- **决定会记住**：你的保留/淘汰决定按文件内容存储，重新扫描不丢失，还能学习你的偏好权重

## 格式支持

JPEG 完整支持；RAW 支持 CR2 / CR3 / NEF / ARW / DNG / PEF / ORF / RAF；HEIC 暂不支持。

## 技术栈

Rust 单文件二进制（内嵌 React 界面），CLIP ViT-B/32 + YuNet 人脸检测 + LAION 美学评分，全部本地运行。构建方式见英文 README。

## 隐私

一切在本机运行。只有你主动触发 VLM 点评时，所选照片才会发给你自己配置的模型服务。

## 摄影部联动

[配置 Kagura 与其他 MCP 客户端，使用本地照片评分](docs/kagura-mcp.md)

# Haru Client — 跨平台桌面客户端

连接远程 Haru 语音模型的桌面客户端,支持 Mac / Windows / Linux。

## 功能

- 🎤 本地麦克风采集 → WebSocket → 远程 Haru 服务器推理
- 🔊 模型语音回传 → 本地扬声器播放 + 虚拟声卡(供 OBS 采集)
- 💬 实时字幕显示
- 🖥️ tkinter GUI(跨平台,无需额外依赖)

## 快速开始

### 1. 安装依赖

```bash
pip install -r client_requirements.txt
```

**系统级依赖:**

| 平台 | 需要安装 |
|------|---------|
| macOS | `brew install portaudio ffmpeg` |
| Windows | 无(纯 Python) |
| Linux | `sudo apt install libportaudio2 ffmpeg` |

### 2. 运行客户端

```bash
python haru_client.py --server http://192.168.1.100:8998
```

把 `--server` 改成你的 Haru 服务器地址。

### 3. OBS 集成(虚拟声卡)

为了让 OBS 能采集到 AI 的语音,需要安装虚拟声卡。
客户端启动时若检测到没有虚拟声卡,会弹窗询问是否自动安装;
也可以随时点 **Set up virtual output...** 按钮手动触发。

**macOS:**
```bash
brew install blackhole-2ch
```
然后在客户端的 "Output" 下拉框里选择 **BlackHole 2ch**。
OBS 添加「音频输入采集」→ 选 BlackHole 2ch。

**Windows:**
1. 下载 [VB-Cable](https://vb-audio.com/Cable/) 并安装
2. 重启后在客户端 "Output" 里选 **CABLE Output**
3. OBS 添加「音频输入采集」→ 选 CABLE Output

## 打包成安装包

在每个目标平台上分别运行:

```bash
./build_client.sh
```

生成的文件在 `dist/` 目录下:
- macOS: `HaruClient`(单文件可执行)或 `.app` bundle
- Windows: `HaruClient.exe`
- Linux: `HaruClient`

### macOS .dmg 打包(可选)

```bash
hdiutil create -volname HaruClient -srcfolder dist -ov -format UDZO HaruClient.dmg
```

## 注意事项

1. **单路对话**:同一时间只能有一个会话连接服务器
2. **延迟**:同局域网下约 230ms/帧(实时率的 1.8 倍),会有轻微滞后
3. **参考音频**:当前版本暂不支持上传参考音频克隆音色(v2 计划)
4. **防火墙**:确保客户端能访问服务器的 8998 端口

## 故障排查

- **"PortAudio library not found"**:安装系统级 portaudio(见上方表格)
- **连接失败**:检查服务器 URL 是否正确,防火墙是否放行
- **没有声音**:检查 Output 设备选择,确认虚拟声卡已安装并设为默认
- **麦克风无输入**:检查系统权限(macOS 需要在「系统偏好设置 → 隐私与安全性 → 麦克风」里授权)

## 开发计划

- [ ] v1.1: 支持上传参考音频(音色克隆)
- [ ] v1.2: 多语言界面切换
- [ ] v2.0: WebRTC 直连(更低延迟)
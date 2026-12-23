# 图片模型接入与提示词优化记录

日期： · 提供方：`qwen-tp`（Aliyun token-plan 网关）

## 1. 连通性测试结论

| 端点 | 结果 |
|---|---|
| `GET /compatible-mode/v1/models` | ✅ HTTP 200，列出 `wan2.7-image`、`wan2.7-image-pro` |
| `POST /compatible-mode/v1/images/generations` | ❌ HTTP 400 `InvalidParameter: url error`（该网关不支持 OpenAI images 路由承载 wan2.7） |
| `POST /api/v1/services/aigc/multimodal-generation/generation` | ✅ **同步出图**，1K 约 13 s，返回临时 OSS PNG URL |
| `qwen3.7-plus` + `chat/completions`（base64 图） | ✅ 视觉判读可用 → 用作自动 QC 回路 |

请求/响应要点（见 `wan_client.py`）：

```jsonc
// request
{ "model": "wan2.7-image",
  "input": { "messages": [ { "role": "user", "content": [ { "text": "<prompt>" } ] } ] },
  "parameters": { "n": 1, "size": "1K|2K|4K", "watermark": false, "thinking_mode": true } }
// response → output.choices[0].message.content[0].image  (临时 URL, 需自行下载)
```

- `size` 只有 1K/2K/4K 总像素档（近方形），`4K` 仅 `wan2.7-image-pro` 文生图。
- `thinking_mode` 为 pro 附加参数；网关若报参数错会自动降级重试。
- Windows 侧 `Invoke-RestMethod`/`curl.exe (Schannel)` 对该域名 TLS 握手失败，
  统一走 venv Python `requests`（OpenSSL 3.5）。

## 2. 提示词优化策略（针对"论文示意图"任务）

第一轮基线测试（朴素提示词）暴露三类缺陷：箭头被裁切、留白失衡、说明性文字乱码。
据此固化为两条模板（`make_figures.py` 中 `STYLE` / `GEO_STYLE`）：

1. **媒介先行**：开头声明 *flat scientific schematic for a peer-reviewed journal
   article* / *isometric cutaway engineering illustration*，直接锚定画风分布区。
2. **构图硬约束**：`pure white background, centered, generous margins, thin crisp
   vector strokes`，显式排除照片质感、阴影块、水印、边框——消灭"AI 感"来源。
3. **受控调色板**：navy/teal/orange/light-gray 四色学术配色，保证系列图并排时风格一致。
4. **文字纪律**（最关键）：扩散模型渲染小字必乱码 → 每图英文标签 ≤4 个、只允许
   *the short exact labels specified below*；几何图一律 `No text labels`，题名交给论文 caption。
5. **组合式描述**：按"面板→元素→相对位置→连接符号"层级描述，数字显式化
   （*3x3 grid, nine arrows, four panels*），降低结构漂移。
6. **意图锚定 QC**：每图携带 `intent` 字段，`qwen3.7-plus` 按"是否达意/风格干净/
   文字乱码"三项输出严格 JSON；不合格时把 `fix_hint` 拼回提示词定向重生成一次。

## 3. 用法

```bash
# 全量 10 图（5 算法 + 5 几何），带 QC 与一次定向重试
.venv\Scripts\python.exe scripts\figures\make_figures.py

# 子集 / 快速草稿（跳过 QC）/ 换模型档位
.venv\Scripts\python.exe scripts\figures\make_figures.py --only f03_bgk_vs_mrt
.venv\Scripts\python.exe scripts\figures\make_figures.py --no-qc --size 1K
```

产物：`docs/figures/<id>.png`（含 `.prompt.txt` sidecar）、`manifest.json`（QC 记录）、
`README.md`（自动索引）。重跑时 manifest 中 `status=ok` 的图自动跳过。

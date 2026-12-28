# ComfyUI-ModelTunnel

**Seedream, Seedance, Veo and GPT-Image nodes for ComfyUI, powered by one ModelTunnel API key.**  
**在 ComfyUI 中通过一个 ModelTunnel API Key 使用 Seedream、Seedance、Veo 与 GPT-Image。**

[English](#english) | [简体中文](#简体中文)

> **Disclosure / 披露声明:** This repository is maintained by ModelTunnel, and the sign-up link below includes a referral code (`ref=G2PC6AE4`). Signing up through it may earn ModelTunnel referral credit or support the maintenance of these nodes, at no extra cost to you.  
> 本仓库由 ModelTunnel 维护，下方注册链接包含推广码（`ref=G2PC6AE4`）。通过该链接注册可能会为 ModelTunnel 带来推广额度或支持本节点的维护，不会增加你的费用。
>
> **Offer / 优惠:** `$0.50 free trial (~52 Seedream 5.0 Flash images) + $1 bonus on $10+ top-up`  
> 新用户可领取 **$0.50 免费试用额度（约 52 张 Seedream 5.0 Flash 图片）+ 单笔充值满 $10 再送 $1**。
>
> **Get an API key / 获取 API Key:** <https://modeltunnel.ai/chat?ref=G2PC6AE4&ch=gh_comfyui>

---

## English

### What this repository provides

Four production-ready ComfyUI nodes that call the hosted ModelTunnel API (`https://modeltunnel.ai/v1`). No model weights are downloaded or run locally.

| Node class | Display name | Endpoint | Returns |
| --- | --- | --- | --- |
| `ModelTunnelSeedreamImage` | ModelTunnel Seedream Image | `POST /v1/images/generations` | `(IMAGE, cost_note)` |
| `ModelTunnelSeedanceVideo` | ModelTunnel Seedance Video | `POST /v1/contents/generations/tasks`, then `GET /v1/contents/generations/tasks/{id}` | `(video_url, task_id, status)` |
| `ModelTunnelVeoVideo` | ModelTunnel Veo Video | `POST /v1/videos` (and `GET /v1/videos/{id}` when queued) | `(video_url, task_id, status)` |
| `ModelTunnelGPTImage` | ModelTunnel GPT Image | `POST /v1/images/generations` | `(IMAGE, cost_note)` |

### Verified pricing — 2026-12-28

All prices are USD effective ModelTunnel rates after the stated discount, verified on **2026-12-28**. Check [modeltunnel.ai/pricing](https://modeltunnel.ai/pricing) before running a large batch.

| Model ID | Type | Effective price | Discount | Notes |
| --- | --- | --- | --- | --- |
| `dola-seedream-5-0-flash-260915` | Image | **$0.00954 / image** | 47% off | Flat rate up to 2848x1600; **no 4K** |
| `dola-seedream-5-5-261028` | Image | **$0.015 / image** at <=1.5K | 25% off | 2K/4K sizes bill at higher pixel tiers |
| `dola-seedream-5-0-pro-260628` | Image | **$0.0261 / image** at <=1.5K | 42% off | Sizes above 1.5K bill at a higher pixel tier |
| `dreamina-seedance-2-0-mini-260615` | Video | **$1.68 / 1M video tokens** | 52% off | ~**$0.18** per 5s 720p clip; no audio/video input |
| `dreamina-seedance-2-0-fast-260128` | Video | **$3.248 / 1M video tokens** | 42% off | ~**$0.35** per 5s 720p clip |
| `veo-3.1-generate-001` | Video | **$0.16 / second** | 20% off | 5s clip ≈ $0.80; native audio |
| `veo-3.1-fast-generate-001` | Video | **$0.08 / second** | 20% off | 5s clip ≈ $0.40; native audio |
| `gpt-image-2.5-flare` | Image | **$3.70 / 1M input** + **$22.20 / 1M output** tokens | 26% off | Token-billed; actual cost depends on usage |
| `gpt-image-2.5-sunburst` | Image | **$3.70 / 1M input** + **$22.20 / 1M output** tokens | 26% off | Token-billed; actual cost depends on usage |
| `gpt-image-2` | Image | **$3.70 / 1M input** + **$22.20 / 1M output** tokens | 26% off | Token-billed; actual cost depends on usage |

`$0.50 free trial (~52 Seedream 5.0 Flash images) + $1 bonus on $10+ top-up`. The trial amount is approximately 52 images at $0.00954 each; bonus and trial availability are subject to ModelTunnel's offer terms.

### Requirements

- ComfyUI (recent version) with Python 3.9+
- `requests`, `pillow`, `numpy`, `torch` (see `requirements.txt`; ComfyUI already ships torch)
- A ModelTunnel API key (`sk-mt-...`)

### Installation

1. Clone this repository into ComfyUI's `custom_nodes` folder:

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/ModelTunnel/ComfyUI-ModelTunnel.git
   cd ComfyUI-ModelTunnel
   pip install -r requirements.txt
   ```

   For ComfyUI Portable on Windows, use the embedded Python, for example:

   ```powershell
   ..\..\python_embeded\python.exe -m pip install -r requirements.txt
   ```

   You can also install it from ComfyUI Manager by searching for **ModelTunnel** once the registry listing is published.

2. Set the API key. The environment variable is recommended because it keeps the key out of workflow JSON:

   ```bash
   # macOS / Linux
   export MODELTUNNEL_API_KEY="sk-mt-your-key"

   # Windows PowerShell
   $env:MODELTUNNEL_API_KEY = "sk-mt-your-key"
   ```

   Alternatively, fill the optional `api_key` field directly on a node. The node field takes priority over the environment variable, and the environment variable is used whenever the field is blank.

3. Restart ComfyUI. The nodes appear under **ModelTunnel/Image** and **ModelTunnel/Video**.

### Nodes

#### ModelTunnel Seedream Image (`ModelTunnelSeedreamImage`)

- **Inputs:** `prompt`, `model` (`dola-seedream-5-0-flash-260915`, `dola-seedream-5-5-261028`, `dola-seedream-5-0-pro-260628`), `size`, optional `watermark` (default `False`), optional `api_key`.
- **Outputs:** `image` (ComfyUI `IMAGE` tensor `[1, H, W, 3]`, float32 in `[0, 1]`), `cost_note` (`STRING` with the model, discount, requested size and estimated price tier).
- Seedream 5.0 Flash is rejected locally for 4K/oversized requests; use a size up to 2848x1600 (for example `1024x1024`, `1536x1536`, `2048x2048`, `2848x1600` or `1600x2848`). Seedream 5.5 and 5.0 Pro accept 1.5K, 2K and 4K sizes; the cost note explains when the requested size is above the <=1.5K base tier.
- Both URL and base64 (`b64_json`) image responses are supported and converted to a ComfyUI image tensor.

#### ModelTunnel Seedance Video (`ModelTunnelSeedanceVideo`)

- **Inputs:** `prompt`, `model` (`dreamina-seedance-2-0-mini-260615`, `dreamina-seedance-2-0-fast-260128`), optional `image_url`, `duration` (default `5`; 4–15 seconds), `resolution` (`480p`, `720p`, `1080p`; default `720p`), `ratio` (default `16:9`), `poll_interval` (default `5.0` seconds), `timeout_sec` (default `900`), `generate_audio` (default `True`), `watermark` (default `False`), `api_key`.
- **Optional `image_url`:** when set, it is added to the task `content` as an `image_url` item and used as the first-frame image. Leave it blank for text-to-video.
- **Outputs:** `video_url`, `task_id`, `status` (all `STRING`). A successful call returns `status = "succeeded"` (or the API's equivalent terminal status).
- **Polling:** the node creates the task with `POST /v1/contents/generations/tasks`, then polls `GET /v1/contents/generations/tasks/{id}` until the task reaches `succeeded`, `failed` or `cancelled`, or `timeout_sec` elapses. Read-only polls retry HTTP 429 and 5xx responses with the configured interval.
- **Errors:** `failed` / `cancelled` raise `ModelTunnelTaskError` with the `task_id` and status. A timeout raises `ModelTunnelTimeoutError` carrying the `task_id` so you can query the task later; do not create a duplicate task.
- **Expiring URL:** `video_url` is a signed URL. Download and persist the MP4 promptly. The node returns the URL rather than downloading the video.

#### ModelTunnel Veo Video (`ModelTunnelVeoVideo`)

- **Inputs:** `prompt`, `model` (`veo-3.1-generate-001`, `veo-3.1-fast-generate-001`), optional `duration` (default `5`), `resolution` (`720p`, `1080p`, `480p`, `4k`; default `720p`), `aspect_ratio` (default `16:9`), `poll_interval`, `timeout_sec`, `watermark`, `api_key`.
- **Endpoint:** `POST /v1/videos`. If ModelTunnel returns a final video URL immediately, the node returns it directly; if the response is queued with an id, the node polls `GET /v1/videos/{id}` until completion or timeout.
- **Outputs:** `video_url`, `task_id`, `status` (all `STRING`). Failure and timeout semantics match the Seedance node.
- **Pricing:** see the verified table above ($0.16/s Generate, $0.08/s Fast, 20% off).

#### ModelTunnel GPT Image (`ModelTunnelGPTImage`)

- **Inputs:** `prompt`, `model` (`gpt-image-2.5-flare`, `gpt-image-2.5-sunburst`, `gpt-image-2`), `size`, optional `watermark` (default `False`), optional `api_key`.
- **Outputs:** `image` (ComfyUI `IMAGE` tensor), `cost_note` (`STRING`).
- Billing is per token ($3.70/1M input + $22.20/1M output, 26% off). When the API response includes `usage.input_tokens` / `usage.output_tokens` (or `prompt_tokens` / `completion_tokens`), `cost_note` includes an estimate for that call; otherwise it shows the rate and notes that actual cost varies by usage.

### Example workflows

Both files are standard ComfyUI workflow JSON and can be dragged onto the ComfyUI canvas or opened from **Workflow → Open**. They leave `api_key` blank and expect `MODELTUNNEL_API_KEY` to be set in the environment; fill the node field instead if you prefer.

- [`examples/seedream_flash_batch.json`](examples/seedream_flash_batch.json): three Seedream 5.0 Flash generations with different prompts and sizes (`1024x1024`, `1536x1536`, `2848x1600`), each connected to a **Preview Image** node. The 2848x1600 output is still inside the flat-rate Flash limit; 4K is intentionally absent.
- [`examples/seedance_mini_draft.json`](examples/seedance_mini_draft.json): one Seedance 2.0 Mini 5s, 720p, 16:9 draft. Its `video_url`, `task_id` and `status` outputs are wired to **Preview Any** nodes so the values are visible in the UI. Download the signed URL promptly after it appears.

### API key and security notes

- Prefer `MODELTUNNEL_API_KEY`. If you type a key into the `api_key` widget, ComfyUI will store it in the workflow JSON; do not share or commit that workflow.
- The key is sent only to `https://modeltunnel.ai/v1`, plus relative ModelTunnel download URLs when a response returns one. It is never sent to third-party signed storage URLs.
- API error responses are surfaced with their HTTP status and ModelTunnel's error message (for example `402` insufficient balance or `403 insufficient_user_quota`).
- Task creation calls are not retried automatically, so a transient failure cannot silently double-charge you. Only read-only polling retries 429/5xx.
- Signed image and video URLs expire; save outputs to your own storage.

### Testing

The test suite mocks HTTP calls with `unittest.mock`, spends no credits and does not require a real API key. `nodes.py` also imports cleanly when `torch` is absent (image conversion then falls back to a NumPy array; ComfyUI itself provides torch in production).

```bash
python3 -m unittest discover -s tests -v
```

### License

MIT © 2026 ModelTunnel. See [`LICENSE`](LICENSE).

---

## 简体中文

### 仓库内容

本仓库提供 4 个可直接安装到 ComfyUI 的自定义节点，全部调用 ModelTunnel 托管 API（`https://modeltunnel.ai/v1`），不在本地下载或运行模型权重。

| 节点类 | 显示名称 | 接口 | 返回 |
| --- | --- | --- | --- |
| `ModelTunnelSeedreamImage` | ModelTunnel Seedream Image | `POST /v1/images/generations` | `(IMAGE, cost_note)` |
| `ModelTunnelSeedanceVideo` | ModelTunnel Seedance Video | `POST /v1/contents/generations/tasks`，随后 `GET /v1/contents/generations/tasks/{id}` | `(video_url, task_id, status)` |
| `ModelTunnelVeoVideo` | ModelTunnel Veo Video | `POST /v1/videos`（排队时轮询 `GET /v1/videos/{id}`） | `(video_url, task_id, status)` |
| `ModelTunnelGPTImage` | ModelTunnel GPT Image | `POST /v1/images/generations` | `(IMAGE, cost_note)` |

### 价格表（核验日期：2026-12-28）

以下均为折扣后的 ModelTunnel 实际美元价格，核验于 **2026-12-28**。批量运行前请以 [modeltunnel.ai/pricing](https://modeltunnel.ai/pricing) 的实时价格为准。

| 模型 ID | 类型 | 实际价格 | 折扣 | 备注 |
| --- | --- | --- | --- | --- |
| `dola-seedream-5-0-flash-260915` | 图片 | **$0.00954 / 张** | 47% off | 最高 2848x1600 统一定价；**不支持 4K** |
| `dola-seedream-5-5-261028` | 图片 | **≤1.5K：$0.015 / 张** | 25% off | 2K/4K 按更高像素档位计费 |
| `dola-seedream-5-0-pro-260628` | 图片 | **≤1.5K：$0.0261 / 张** | 42% off | 超过 1.5K 按更高像素档位计费 |
| `dreamina-seedance-2-0-mini-260615` | 视频 | **$1.68 / 1M video tokens** | 52% off | 5 秒 720p 约 **$0.18**；no audio/video input |
| `dreamina-seedance-2-0-fast-260128` | 视频 | **$3.248 / 1M video tokens** | 42% off | 5 秒 720p 约 **$0.35** |
| `veo-3.1-generate-001` | 视频 | **$0.16 / 秒** | 20% off | 5 秒约 $0.80；原生音频 |
| `veo-3.1-fast-generate-001` | 视频 | **$0.08 / 秒** | 20% off | 5 秒约 $0.40；原生音频 |
| `gpt-image-2.5-flare` | 图片 | **输入 $3.70 / 1M + 输出 $22.20 / 1M tokens** | 26% off | 按 token 计费，实际费用取决于用量 |
| `gpt-image-2.5-sunburst` | 图片 | **输入 $3.70 / 1M + 输出 $22.20 / 1M tokens** | 26% off | 按 token 计费，实际费用取决于用量 |
| `gpt-image-2` | 图片 | **输入 $3.70 / 1M + 输出 $22.20 / 1M tokens** | 26% off | 按 token 计费，实际费用取决于用量 |

**新用户优惠：$0.50 免费试用额度（约 52 张 Seedream 5.0 Flash 图片），单笔充值满 $10 再送 $1。** 试用额度按每张 $0.00954 估算约 52 张；活动名额、赠送条件以 ModelTunnel 官方说明为准。

**获取 API Key：** <https://modeltunnel.ai/chat?ref=G2PC6AE4&ch=gh_comfyui>

### 环境要求

- 较新版本的 ComfyUI，Python 3.9+
- `requests`、`pillow`、`numpy`、`torch`（见 `requirements.txt`，ComfyUI 通常已自带 torch）
- ModelTunnel API Key（`sk-mt-...`）

### 安装

1. 将仓库克隆到 ComfyUI 的 `custom_nodes` 目录并安装依赖：

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/ModelTunnel/ComfyUI-ModelTunnel.git
   cd ComfyUI-ModelTunnel
   pip install -r requirements.txt
   ```

   Windows 便携版可使用内置 Python：

   ```powershell
   ..\..\python_embeded\python.exe -m pip install -r requirements.txt
   ```

   也可以在 ComfyUI Manager 中搜索 **ModelTunnel** 安装（注册表上架后）。

2. 配置 API Key，推荐使用环境变量，避免把 Key 写入工作流 JSON：

   ```bash
   # macOS / Linux
   export MODELTUNNEL_API_KEY="sk-mt-your-key"

   # Windows PowerShell
   $env:MODELTUNNEL_API_KEY = "sk-mt-your-key"
   ```

   也可以直接填写节点上的可选 `api_key` 字段。字段非空时优先使用字段值；字段留空时自动读取 `MODELTUNNEL_API_KEY`。

3. 重启 ComfyUI，节点会出现在 **ModelTunnel/Image** 和 **ModelTunnel/Video** 分类下。

### 节点说明

#### ModelTunnel Seedream Image（`ModelTunnelSeedreamImage`）

- **输入：** `prompt`、`model`（`dola-seedream-5-0-flash-260915`、`dola-seedream-5-5-261028`、`dola-seedream-5-0-pro-260628`）、`size`，可选 `watermark`（默认 `False`）、`api_key`。
- **输出：** `image`（ComfyUI `IMAGE` 张量，形状 `[1, H, W, 3]`，float32，范围 `[0, 1]`）、`cost_note`（`STRING`，包含模型、折扣、请求尺寸和估算价格档位）。
- Seedream 5.0 Flash 对 4K/超限尺寸会本地拒绝；请使用不超过 2848x1600 的尺寸（如 `1024x1024`、`1536x1536`、`2048x2048`、`2848x1600`、`1600x2848`）。Seedream 5.5 和 5.0 Pro 可选 1.5K、2K、4K 尺寸；当尺寸超过 ≤1.5K 基础档位时，`cost_note` 会提示按更高像素档位计费。
- 同时支持 URL 与 base64（`b64_json`）两种图片返回格式，并统一转换为 ComfyUI 图片张量。

#### ModelTunnel Seedance Video（`ModelTunnelSeedanceVideo`）

- **输入：** `prompt`、`model`（`dreamina-seedance-2-0-mini-260615`、`dreamina-seedance-2-0-fast-260128`），可选 `image_url`、`duration`（默认 `5`，4–15 秒）、`resolution`（`480p` / `720p` / `1080p`，默认 `720p`）、`ratio`（默认 `16:9`）、`poll_interval`（默认 `5.0` 秒）、`timeout_sec`（默认 `900`）、`generate_audio`（默认 `True`）、`watermark`（默认 `False`）、`api_key`。
- **可选 `image_url`：** 填写后会作为 `image_url` 内容项加入任务 `content`，用作首帧图；留空即为文生视频。
- **输出：** `video_url`、`task_id`、`status`（均为 `STRING`）。成功时 `status = "succeeded"`（或接口返回的等价终态）。
- **轮询：** 先 `POST /v1/contents/generations/tasks` 创建任务，再轮询 `GET /v1/contents/generations/tasks/{id}`，直到 `succeeded`、`failed`、`cancelled` 或超过 `timeout_sec`。只读轮询遇到 HTTP 429/5xx 会按 `poll_interval` 重试。
- **错误处理：** 任务 `failed` / `cancelled` 会抛出带 `task_id` 和状态的 `ModelTunnelTaskError`；超时会抛出携带 `task_id` 的 `ModelTunnelTimeoutError`，之后可继续查询该任务，**不要重复创建任务**。
- **临时链接：** `video_url` 是带签名的临时地址，请尽快下载转存 MP4；节点只返回 URL，不自动下载视频。

#### ModelTunnel Veo Video（`ModelTunnelVeoVideo`）

- **输入：** `prompt`、`model`（`veo-3.1-generate-001`、`veo-3.1-fast-generate-001`），可选 `duration`（默认 `5`）、`resolution`（`720p` / `1080p` / `480p` / `4k`，默认 `720p`）、`aspect_ratio`（默认 `16:9`）、`poll_interval`、`timeout_sec`、`watermark`、`api_key`。
- **接口：** `POST /v1/videos`。若接口直接返回最终视频地址，则立即返回；若返回排队任务 id，则轮询 `GET /v1/videos/{id}` 直到完成或超时。
- **输出：** `video_url`、`task_id`、`status`（均为 `STRING`），失败与超时行为与 Seedance 节点一致。
- **价格：** Generate $0.16/秒、Fast $0.08/秒，均 20% off，详见上方价格表。

#### ModelTunnel GPT Image（`ModelTunnelGPTImage`）

- **输入：** `prompt`、`model`（`gpt-image-2.5-flare`、`gpt-image-2.5-sunburst`、`gpt-image-2`）、`size`，可选 `watermark`（默认 `False`）、`api_key`。
- **输出：** `image`（ComfyUI `IMAGE` 张量）、`cost_note`（`STRING`）。
- 按 token 计费：输入 $3.70/1M + 输出 $22.20/1M tokens（26% off）。如果接口返回 `usage.input_tokens` / `usage.output_tokens`（或 `prompt_tokens` / `completion_tokens`），`cost_note` 会给出本次调用的估算费用；否则显示费率并提示实际费用取决于用量。

### 示例工作流

两个示例均为合法的 ComfyUI 工作流 JSON，可直接拖入画布，或通过 **Workflow → Open** 打开。示例中 `api_key` 留空，默认读取环境变量 `MODELTUNNEL_API_KEY`；也可以自行填写节点字段。

- [`examples/seedream_flash_batch.json`](examples/seedream_flash_batch.json)：3 个不同提示词和尺寸的 Seedream 5.0 Flash 生成节点（`1024x1024`、`1536x1536`、`2848x1600`），各自连接 **Preview Image**。2848x1600 仍在 Flash 统一定价范围内，示例特意未使用 4K。
- [`examples/seedance_mini_draft.json`](examples/seedance_mini_draft.json)：1 个 Seedance 2.0 Mini 的 5 秒、720p、16:9 草稿节点，`video_url`、`task_id`、`status` 分别接到 **Preview Any**，方便在界面查看。拿到签名 URL 后请尽快下载。

### API Key 与安全提示

- 建议使用 `MODELTUNNEL_API_KEY`。如果把 Key 填进 `api_key` 控件，ComfyUI 会将其保存在工作流 JSON 中，请勿分享或提交该工作流。
- Key 仅发送给 `https://modeltunnel.ai/v1` 以及接口返回的 ModelTunnel 相对下载路径，不会发送给第三方签名存储地址。
- 接口错误会带上 HTTP 状态码和 ModelTunnel 错误信息（例如 `402` 余额不足、`403 insufficient_user_quota`）。
- 创建任务不会自动重试，避免网络抖动导致重复扣费；只有只读轮询会对 429/5xx 重试。
- 图片与视频签名 URL 会过期，请及时保存到自己的存储。

### 测试

测试使用 `unittest.mock` 模拟 HTTP 请求，不消耗额度，也不需要真实 API Key。`nodes.py` 在未安装 `torch` 时也能正常导入（图片转换退化为 NumPy 数组；实际 ComfyUI 环境自带 torch）。

```bash
python3 -m unittest discover -s tests -v
```

### 许可证

MIT © 2026 ModelTunnel，详见 [`LICENSE`](LICENSE)。

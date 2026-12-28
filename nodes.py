"""ComfyUI nodes for the ModelTunnel image and video APIs.

The nodes in this module call the hosted ModelTunnel API at
``https://modeltunnel.ai/v1``.  Nothing is generated locally; an API key can
be supplied through the node or through the ``MODELTUNNEL_API_KEY``
environment variable.

Pricing comments and cost notes reflect ModelTunnel's published rates
verified on 2026-12-28.  Video output URLs are signed and expire, so download
and persist them promptly after a task succeeds.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
import re
import time
from collections.abc import Mapping
from typing import Any, Dict, Optional, Tuple
from urllib.parse import quote

import numpy as np
import requests
from PIL import Image

try:  # ComfyUI always ships torch; allowing it to be absent keeps tests/imports graceful.
    import torch
except ImportError:  # pragma: no cover - exercised when torch is unavailable
    torch = None  # type: ignore[assignment]


PLUGIN_VERSION = "1.0.0"
API_BASE = "https://modeltunnel.ai/v1"

IMAGE_REQUEST_TIMEOUT = 180
IMAGE_DOWNLOAD_TIMEOUT = 120
TASK_CREATE_TIMEOUT = 60
TASK_POLL_TIMEOUT = 30
VIDEO_CREATE_TIMEOUT = 180
VIDEO_POLL_TIMEOUT = 60

SUCCESS_STATUSES = frozenset({"succeeded", "success", "completed", "complete", "done"})
FAILURE_STATUSES = frozenset({"failed", "failure", "error", "cancelled", "canceled"})

# ---------------------------------------------------------------------------
# Model catalog and 2026-12-28 verified pricing
# ---------------------------------------------------------------------------

SEEDREAM_FLASH_MODEL = "dola-seedream-5-0-flash-260915"
SEEDREAM_FLASH_MAX_WIDTH = 2848
SEEDREAM_FLASH_MAX_HEIGHT = 2848
SEEDREAM_FLASH_MAX_PIXELS = 2848 * 1600
# ModelTunnel's <=1.5K output tier boundary (1024x1024 and 1536x1536 are inside it).
SEEDREAM_15K_MAX_PIXELS = 2_601_123.84

SEEDREAM_MODELS: Dict[str, Dict[str, Any]] = {
    SEEDREAM_FLASH_MODEL: {
        "display_name": "Seedream 5.0 Flash",
        "price_usd": 0.00954,
        "discount_percent": 47,
        "flat": True,
        "pricing_note": "flat per image up to 2848x1600; no 4K",
    },
    "dola-seedream-5-5-261028": {
        "display_name": "Seedream 5.5",
        "price_usd": 0.015,
        "discount_percent": 25,
        "flat": False,
        "pricing_note": "$0.015/image at <=1.5K; 2K/4K bill at higher pixel tiers",
    },
    "dola-seedream-5-0-pro-260628": {
        "display_name": "Seedream 5.0 Pro",
        "price_usd": 0.0261,
        "discount_percent": 42,
        "flat": False,
        "pricing_note": "$0.0261/image at <=1.5K; larger sizes bill at a higher tier",
    },
}

SEEDREAM_SIZES = [
    "1024x1024",
    "1536x1536",
    "2048x2048",
    "2848x1600",
    "1600x2848",
    "2880x2880",
]

SEEDANCE_MODELS: Dict[str, Dict[str, Any]] = {
    "dreamina-seedance-2-0-mini-260615": {
        "display_name": "Seedance 2.0 Mini",
        "price_per_million_usd": 1.68,
        "discount_percent": 52,
        "approx_5s_720p_usd": 0.18,
        "pricing_note": "no audio/video input tier; ~$0.18 per 5s 720p clip",
    },
    "dreamina-seedance-2-0-fast-260128": {
        "display_name": "Seedance 2.0 Fast",
        "price_per_million_usd": 3.248,
        "discount_percent": 42,
        "approx_5s_720p_usd": 0.35,
        "pricing_note": "~$0.35 per 5s 720p clip",
    },
}

SEEDANCE_RESOLUTIONS = ["480p", "720p", "1080p"]
SEEDANCE_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "adaptive"]

VEO_MODELS: Dict[str, Dict[str, Any]] = {
    "veo-3.1-generate-001": {
        "display_name": "Veo 3.1 Generate",
        "price_per_second_usd": 0.16,
        "discount_percent": 20,
    },
    "veo-3.1-fast-generate-001": {
        "display_name": "Veo 3.1 Fast",
        "price_per_second_usd": 0.08,
        "discount_percent": 20,
    },
}

VEO_RESOLUTIONS = ["720p", "1080p", "480p", "4k"]
VEO_ASPECT_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]

GPT_IMAGE_MODELS: Dict[str, Dict[str, Any]] = {
    "gpt-image-2.5-flare": {
        "display_name": "GPT-Image 2.5 Flare",
        "input_per_million_usd": 3.70,
        "output_per_million_usd": 22.20,
        "discount_percent": 26,
    },
    "gpt-image-2.5-sunburst": {
        "display_name": "GPT-Image 2.5 Sunburst",
        "input_per_million_usd": 3.70,
        "output_per_million_usd": 22.20,
        "discount_percent": 26,
    },
    "gpt-image-2": {
        "display_name": "GPT-Image 2",
        "input_per_million_usd": 3.70,
        "output_per_million_usd": 22.20,
        "discount_percent": 26,
    },
}

GPT_IMAGE_SIZES = [
    "1024x1024",
    "1536x1024",
    "1024x1536",
    "2048x2048",
    "2848x1600",
    "1600x2848",
    "2880x2880",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ModelTunnelError(RuntimeError):
    """Base exception for failures raised by these nodes."""


class ModelTunnelAPIError(ModelTunnelError):
    """Non-2xx response from ModelTunnel (or an error object in a 2xx body)."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ModelTunnelTaskError(ModelTunnelError):
    """An asynchronous video task reached a failed or cancelled state."""

    def __init__(self, message: str, *, task_id: str, status: str) -> None:
        super().__init__(message)
        self.task_id = task_id
        self.status = status


class ModelTunnelTimeoutError(TimeoutError):
    """Polling exceeded ``timeout_sec``; the task may still finish server-side."""

    def __init__(
        self, message: str, *, task_id: Optional[str] = None, status: Optional[str] = None
    ) -> None:
        super().__init__(message)
        self.task_id = task_id
        self.status = status


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _api_base() -> str:
    return API_BASE.rstrip("/")


def _origin() -> str:
    base = _api_base()
    return base[:-3] if base.endswith("/v1") else base


def _images_url() -> str:
    return f"{_api_base()}/images/generations"


def _video_tasks_url() -> str:
    return f"{_api_base()}/contents/generations/tasks"


def _video_task_url(task_id: str) -> str:
    return f"{_video_tasks_url()}/{quote(str(task_id), safe='')}"


def _videos_url() -> str:
    return f"{_api_base()}/videos"


def _video_url(task_id: str) -> str:
    return f"{_videos_url()}/{quote(str(task_id), safe='')}"


def _resolve_api_key(api_key: Optional[str]) -> str:
    key = str(api_key).strip() if api_key is not None else ""
    if not key:
        key = os.environ.get("MODELTUNNEL_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "ModelTunnel API key is missing: pass api_key or set the "
            "MODELTUNNEL_API_KEY environment variable."
        )
    return key


def _validate_model(model: Any, catalog: Mapping[str, Any], node_name: str) -> str:
    model_id = str(model).strip() if model is not None else ""
    if model_id not in catalog:
        expected = ", ".join(catalog.keys())
        raise ValueError(
            f"{node_name}: unsupported model {model!r}. Expected one of: {expected}"
        )
    return model_id


def _validate_prompt(prompt: Any) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")
    return prompt.strip()


def _parse_size(size: Any) -> Tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*[xX×]\s*(\d+)\s*", str(size or ""))
    if not match:
        raise ValueError(
            f"size must use WIDTHxHEIGHT format, for example '1024x1024'; got {size!r}."
        )
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        raise ValueError(f"size dimensions must be positive; got {size!r}.")
    return width, height


def _validate_size(size: Any) -> str:
    width, height = _parse_size(size)
    return f"{width}x{height}"


def _coerce_int(value: Any, name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be an integer between {minimum} and {maximum}."
        ) from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{name} must be a whole number; got {value!r}.")
    if not minimum <= number <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}; got {value!r}.")
    return number


def _coerce_positive_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number; got {value!r}.") from exc
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive number; got {value!r}.")
    return number


def _auth_headers(api_key: str, *, json_body: bool = False) -> Dict[str, str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "User-Agent": f"ComfyUI-ModelTunnel/{PLUGIN_VERSION}",
    }
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


def _payload_error(data: Any) -> str:
    if not isinstance(data, dict):
        return str(data)[:800]
    err = data.get("error")
    if isinstance(err, dict):
        message = err.get("message") or err.get("detail") or err.get("code") or err.get("type")
        if message:
            return str(message)[:800]
        return json.dumps(err, ensure_ascii=False)[:800]
    if err:
        return str(err)[:800]
    for key in ("message", "detail", "reason", "msg", "error_description"):
        value = data.get(key)
        if value:
            return str(value)[:800]
    return json.dumps(data, ensure_ascii=False)[:800]


def _response_error(response: Any) -> str:
    try:
        data = response.json()
    except Exception:
        data = None
    if isinstance(data, dict):
        return _payload_error(data)
    text = getattr(response, "text", "")
    if isinstance(text, str) and text.strip():
        return text.strip()[:800]
    return "no error details"


def _response_status(response: Any) -> int:
    """Return an integer HTTP status, tolerating minimal mock response objects."""
    raw = getattr(response, "status_code", 200)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 200 if bool(getattr(response, "ok", False)) else 500


def _post_json(
    context: str,
    url: str,
    api_key: str,
    payload: Dict[str, Any],
    *,
    timeout: float,
) -> Dict[str, Any]:
    try:
        response = requests.post(
            url,
            headers=_auth_headers(api_key, json_body=True),
            json=payload,
            timeout=timeout,
        )
    except requests.exceptions.RequestException as exc:
        raise ModelTunnelError(f"{context} request failed: {exc}") from exc

    status_code = _response_status(response)
    if status_code >= 400:
        raise ModelTunnelAPIError(
            f"{context} failed (HTTP {status_code}): {_response_error(response)}",
            status_code=status_code,
        )
    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        raise ModelTunnelAPIError(
            f"{context} failed: {_response_error(response)}",
            status_code=status_code or None,
        ) from exc
    try:
        data = response.json()
    except ValueError as exc:
        raise ModelTunnelError(
            f"{context} returned a non-JSON response (HTTP {status_code})."
        ) from exc
    if not isinstance(data, dict):
        raise ModelTunnelError(
            f"{context} returned an unexpected JSON payload ({type(data).__name__})."
        )
    return data


def _get_json(context: str, url: str, api_key: str, *, timeout: float) -> Dict[str, Any]:
    try:
        response = requests.get(
            url,
            headers=_auth_headers(api_key),
            timeout=timeout,
        )
    except requests.exceptions.RequestException as exc:
        raise ModelTunnelError(f"{context} request failed: {exc}") from exc

    status_code = _response_status(response)
    if status_code >= 400:
        raise ModelTunnelAPIError(
            f"{context} failed (HTTP {status_code}): {_response_error(response)}",
            status_code=status_code,
        )
    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        raise ModelTunnelAPIError(
            f"{context} failed: {_response_error(response)}",
            status_code=status_code or None,
        ) from exc
    try:
        data = response.json()
    except ValueError as exc:
        raise ModelTunnelError(
            f"{context} returned a non-JSON response (HTTP {status_code})."
        ) from exc
    if not isinstance(data, dict):
        raise ModelTunnelError(
            f"{context} returned an unexpected JSON payload ({type(data).__name__})."
        )
    return data


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def _image_item(data: Dict[str, Any]) -> Dict[str, Any]:
    """Find the first image result in common OpenAI-compatible response shapes."""
    for key in ("data", "output", "result"):
        value = data.get(key)
        if isinstance(value, list):
            if value and isinstance(value[0], str):
                return {"url": value[0]}
            for item in value:
                if isinstance(item, dict) and _item_has_image(item):
                    return item
        elif isinstance(value, dict):
            if _item_has_image(value):
                return value
            nested = _image_item(value)
            if nested:
                return nested
    if _item_has_image(data):
        return data
    return {}


def _item_has_image(item: Mapping[str, Any]) -> bool:
    if any(item.get(key) for key in ("b64_json", "b64", "base64", "url", "image_url", "imageUrl")):
        return True
    return False


def _extract_image_source(data: Dict[str, Any]) -> Tuple[str, str]:
    item = _image_item(data)
    if not item:
        if data.get("error"):
            raise ModelTunnelAPIError(
                f"ModelTunnel image generation returned an error: {_payload_error(data)}"
            )
        raise ModelTunnelError(
            "ModelTunnel image response did not contain image data (expected data[0].url or data[0].b64_json)."
        )

    for key in ("b64_json", "b64", "base64"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return "b64", value.strip()

    for key in ("url", "image_url", "imageUrl"):
        value = item.get(key)
        if isinstance(value, dict):
            value = value.get("url")
        if isinstance(value, str) and value.strip():
            return "url", value.strip()

    raise ModelTunnelError(
        "ModelTunnel image result did not contain a URL or base64 image payload."
    )


def _decode_base64_image(value: str) -> bytes:
    raw = value.strip()
    if raw.startswith("data:"):
        return _decode_data_uri(raw)
    try:
        return base64.b64decode(raw, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ModelTunnelError("ModelTunnel returned invalid base64 image data.") from exc


def _decode_data_uri(uri: str) -> bytes:
    try:
        header, encoded = uri.split(",", 1)
    except ValueError as exc:
        raise ModelTunnelError("Invalid data URI in image response.") from exc
    if ";base64" not in header:
        raise ModelTunnelError("Only base64-encoded data URIs are supported for images.")
    try:
        return base64.b64decode(encoded, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ModelTunnelError("Invalid base64 data URI in image response.") from exc


def _download_bytes(url: str, api_key: str, *, context: str = "image download") -> bytes:
    if url.startswith("data:"):
        return _decode_data_uri(url)

    headers: Optional[Dict[str, str]] = None
    if url.startswith("/"):
        url = f"{_origin()}{url}"
        headers = {"Authorization": f"Bearer {api_key}"}

    try:
        if headers is None:
            response = requests.get(url, timeout=IMAGE_DOWNLOAD_TIMEOUT)
        else:
            response = requests.get(
                url, headers=headers, timeout=IMAGE_DOWNLOAD_TIMEOUT
            )
    except requests.exceptions.RequestException as exc:
        raise ModelTunnelError(f"ModelTunnel {context} failed: {exc}") from exc

    status_code = _response_status(response)
    if status_code >= 400:
        raise ModelTunnelError(
            f"ModelTunnel {context} failed (HTTP {status_code}): {_response_error(response)}"
        )
    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        raise ModelTunnelError(
            f"ModelTunnel {context} failed: {_response_error(response)}"
        ) from exc
    content = response.content
    if not content:
        raise ModelTunnelError(f"ModelTunnel {context} returned an empty body.")
    return content


def _bytes_to_comfy_image(data: bytes) -> Any:
    if not data:
        raise ModelTunnelError("ModelTunnel returned empty image data.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            rgb = image.convert("RGB")
            array = np.asarray(rgb, dtype=np.float32) / 255.0
    except Exception as exc:
        raise ModelTunnelError(f"Could not decode the image returned by ModelTunnel: {exc}") from exc

    array = np.ascontiguousarray(array, dtype=np.float32)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ModelTunnelError(
            f"Decoded image has unexpected shape {array.shape}; expected (height, width, 3)."
        )
    # ComfyUI IMAGE tensors are [batch, height, width, channels] float32 in [0, 1].
    if torch is None:
        return array[None, ...]
    return torch.from_numpy(array).unsqueeze(0)


def _decode_image_response(data: Dict[str, Any], api_key: str) -> Any:
    source_type, source = _extract_image_source(data)
    if source_type == "b64":
        raw = _decode_base64_image(source)
    else:
        raw = _download_bytes(source, api_key, context="image download")
    return _bytes_to_comfy_image(raw)


def _format_usd(value: float, *, max_decimals: int = 5) -> str:
    text = f"{value:.{max_decimals}f}".rstrip("0").rstrip(".")
    return text or "0"


def _seedream_cost_note(model: str, size: str) -> str:
    info = SEEDREAM_MODELS[model]
    display = info["display_name"]
    price = _format_usd(float(info["price_usd"]))
    discount = info["discount_percent"]
    width, height = _parse_size(size)
    pixels = width * height

    if info["flat"]:
        return (
            f"Estimated cost: ${price}/image for 1 image ({display}, {model}; {discount}% off). "
            f"Flat rate up to 2848x1600, no 4K; requested size {size}."
        )
    if pixels <= SEEDREAM_15K_MAX_PIXELS:
        return (
            f"Estimated cost: ${price}/image for 1 image ({display}, {model}; {discount}% off "
            f"at <=1.5K). Requested size {size}; 2K/4K sizes bill at higher pixel tiers."
        )
    return (
        f"Base rate for {display} ({model}) is ${price}/image at <=1.5K ({discount}% off). "
        f"Requested size {size} is above 1.5K and bills at ModelTunnel's higher pixel tier."
    )


def _gpt_cost_note(model: str, usage: Optional[Mapping[str, Any]]) -> str:
    info = GPT_IMAGE_MODELS[model]
    display = info["display_name"]
    input_rate = f"${info['input_per_million_usd']:.2f}"
    output_rate = f"${info['output_per_million_usd']:.2f}"
    discount = info["discount_percent"]
    base = (
        f"{display} ({model}): {input_rate}/1M input tokens + {output_rate}/1M output tokens "
        f"({discount}% off)."
    )

    if isinstance(usage, Mapping):
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
        if (
            isinstance(input_tokens, (int, float))
            and not isinstance(input_tokens, bool)
            and isinstance(output_tokens, (int, float))
            and not isinstance(output_tokens, bool)
        ):
            estimated = (
                float(input_tokens) / 1_000_000 * float(info["input_per_million_usd"])
                + float(output_tokens) / 1_000_000 * float(info["output_per_million_usd"])
            )
            return (
                f"{base} This call: {int(input_tokens):,} input + {int(output_tokens):,} output "
                f"tokens = ~${estimated:.5f}."
            )

    return f"{base} Actual cost depends on prompt and image tokens; see the response usage."


# ---------------------------------------------------------------------------
# Video helpers
# ---------------------------------------------------------------------------


def _normalize_status(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _task_error_detail(data: Mapping[str, Any]) -> str:
    err = data.get("error")
    if isinstance(err, dict):
        message = err.get("message") or err.get("detail") or err.get("code")
        if message:
            return str(message)[:800]
        return json.dumps(err, ensure_ascii=False)[:800]
    if err:
        return str(err)[:800]
    for key in ("message", "detail", "reason", "msg"):
        value = data.get(key)
        if value:
            return str(value)[:800]
    return "no error details"


def _extract_task_id(data: Any, *, depth: int = 0) -> str:
    if depth > 3 or not isinstance(data, Mapping):
        return ""
    for key in ("id", "task_id", "taskId", "request_id", "requestId"):
        value = data.get(key)
        if value is not None and not isinstance(value, (dict, list)):
            text = str(value).strip()
            if text:
                return text
    for key in ("data", "result", "task"):
        nested = data.get(key)
        if isinstance(nested, Mapping):
            found = _extract_task_id(nested, depth=depth + 1)
            if found:
                return found
    return ""


def _extract_video_url(value: Any, *, depth: int = 0) -> str:
    """Extract a video URL from the response shapes used by ModelTunnel/OpenAI."""
    if depth > 4:
        return ""
    if isinstance(value, list):
        for item in value[:5]:
            found = _extract_video_url(item, depth=depth + 1)
            if found:
                return found
        return ""
    if not isinstance(value, Mapping):
        return ""

    for key in ("video_url", "videoUrl"):
        candidate = value.get(key)
        if isinstance(candidate, Mapping):
            candidate = candidate.get("url")
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    content = value.get("content")
    if isinstance(content, Mapping):
        found = _extract_video_url(content, depth=depth + 1)
        if found:
            return found
    elif isinstance(content, list):
        for item in content[:5]:
            if not isinstance(item, Mapping):
                continue
            item_type = item.get("type")
            if item_type in (None, "video", "video_url", "output_video"):
                candidate = item.get("video_url") or item.get("url")
                if isinstance(candidate, Mapping):
                    candidate = candidate.get("url")
                if isinstance(candidate, str) and candidate.strip():
                    return candidate.strip()

    for key in ("url", "output_url", "download_url"):
        candidate = value.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    for key in ("output", "result", "data", "video"):
        nested = value.get(key)
        if isinstance(nested, (Mapping, list)):
            found = _extract_video_url(nested, depth=depth + 1)
            if found:
                return found
    return ""


def _poll_video_task(
    *,
    context: str,
    task_id: str,
    poll_url: str,
    api_key: str,
    poll_interval: float,
    timeout_sec: float,
    request_timeout: float,
) -> Tuple[str, str, str]:
    deadline = time.monotonic() + timeout_sec
    last_status = "unknown"

    while True:
        try:
            data = _get_json(
                f"{context} task poll",
                poll_url,
                api_key,
                timeout=request_timeout,
            )
        except ModelTunnelAPIError as exc:
            # Polling is read-only, so retrying 429/5xx cannot double-charge a task.
            if exc.status_code == 429 or (
                exc.status_code is not None and exc.status_code >= 500
            ):
                now = time.monotonic()
                if now >= deadline:
                    raise ModelTunnelTimeoutError(
                        f"{context} task {task_id} timed out after {timeout_sec:g}s while polling "
                        f"(last status: {last_status}). Keep the task_id and poll again later; "
                        "do not create a duplicate task.",
                        task_id=task_id,
                        status=last_status,
                    ) from exc
                time.sleep(min(poll_interval, max(0.0, deadline - now)))
                continue
            raise

        status = _normalize_status(data.get("status") or data.get("state"))
        if status:
            last_status = status

        if status in SUCCESS_STATUSES:
            video_url = _extract_video_url(data)
            if not video_url:
                raise ModelTunnelError(
                    f"{context} task {task_id} reported status '{status}' but returned no video URL."
                )
            return video_url, task_id, status

        if status in FAILURE_STATUSES:
            raise ModelTunnelTaskError(
                f"{context} task {task_id} ended with status '{status}': "
                f"{_task_error_detail(data)}. Keep the task_id for support; do not retry the "
                "create call automatically.",
                task_id=task_id,
                status=status,
            )

        now = time.monotonic()
        if now >= deadline:
            raise ModelTunnelTimeoutError(
                f"{context} task {task_id} timed out after {timeout_sec:g}s "
                f"(last status: {last_status}). Keep the task_id and poll again later; "
                "do not create a duplicate task.",
                task_id=task_id,
                status=last_status,
            )
        time.sleep(min(poll_interval, max(0.0, deadline - now)))


# ---------------------------------------------------------------------------
# ComfyUI nodes
# ---------------------------------------------------------------------------


class ModelTunnelSeedreamImage:
    """Generate an image with Seedream 5.0 Flash, Seedream 5.5 or Seedream 5.0 Pro."""

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "cost_note")
    FUNCTION = "generate"
    CATEGORY = "ModelTunnel/Image"
    DESCRIPTION = (
        "Generate one image through ModelTunnel's OpenAI-compatible image endpoint. "
        "Seedream 5.0 Flash is flat-rate up to 2848x1600 and has no 4K option."
    )
    SEARCH_ALIASES = ["modeltunnel", "seedream", "text to image", "image generation"]

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (
                    list(SEEDREAM_MODELS.keys()),
                    {"default": SEEDREAM_FLASH_MODEL},
                ),
                "size": (list(SEEDREAM_SIZES), {"default": "1024x1024"}),
            },
            "optional": {
                "watermark": ("BOOLEAN", {"default": False}),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional. Falls back to the MODELTUNNEL_API_KEY environment variable.",
                    },
                ),
            },
        }

    def generate(
        self,
        prompt: str,
        model: str,
        size: str,
        watermark: bool = False,
        api_key: str = "",
    ) -> Tuple[Any, str]:
        api_key = _resolve_api_key(api_key)
        model = _validate_model(model, SEEDREAM_MODELS, "ModelTunnelSeedreamImage")
        prompt = _validate_prompt(prompt)
        size = _validate_size(size)
        width, height = _parse_size(size)

        if model == SEEDREAM_FLASH_MODEL and (
            width > SEEDREAM_FLASH_MAX_WIDTH
            or height > SEEDREAM_FLASH_MAX_HEIGHT
            or width * height > SEEDREAM_FLASH_MAX_PIXELS
        ):
            raise ValueError(
                f"ModelTunnelSeedreamImage: {SEEDREAM_FLASH_MODEL} supports flat-rate sizes up "
                f"to 2848x1600 and has no 4K option; got size {size!r}. Choose a smaller size or "
                "switch to Seedream 5.5 / Seedream 5.0 Pro."
            )

        payload = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "n": 1,
            "watermark": bool(watermark),
        }
        data = _post_json(
            "Seedream image generation",
            _images_url(),
            api_key,
            payload,
            timeout=IMAGE_REQUEST_TIMEOUT,
        )
        image = _decode_image_response(data, api_key)
        return image, _seedream_cost_note(model, size)


class ModelTunnelSeedanceVideo:
    """Create and poll a Seedance 2.0 Mini/Fast video generation task."""

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_url", "task_id", "status")
    FUNCTION = "generate"
    CATEGORY = "ModelTunnel/Video"
    DESCRIPTION = (
        "Create an asynchronous Seedance 2.0 Mini/Fast task at ModelTunnel, poll it until "
        "completion and return the signed video_url, task_id and final status. The URL expires, "
        "so download the MP4 promptly."
    )
    SEARCH_ALIASES = ["modeltunnel", "seedance", "text to video", "image to video"]

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (
                    list(SEEDANCE_MODELS.keys()),
                    {"default": "dreamina-seedance-2-0-mini-260615"},
                ),
            },
            "optional": {
                "image_url": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional public image URL used as the first frame.",
                    },
                ),
                "duration": (
                    "INT",
                    {"default": 5, "min": 4, "max": 15, "step": 1},
                ),
                "resolution": (
                    list(SEEDANCE_RESOLUTIONS),
                    {"default": "720p"},
                ),
                "ratio": (
                    list(SEEDANCE_RATIOS),
                    {"default": "16:9"},
                ),
                "poll_interval": (
                    "FLOAT",
                    {"default": 5.0, "min": 0.5, "max": 60.0, "step": 0.5},
                ),
                "timeout_sec": (
                    "INT",
                    {"default": 900, "min": 30, "max": 7200, "step": 30},
                ),
                "generate_audio": ("BOOLEAN", {"default": True}),
                "watermark": ("BOOLEAN", {"default": False}),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional. Falls back to the MODELTUNNEL_API_KEY environment variable.",
                    },
                ),
            },
        }

    def generate(
        self,
        prompt: str,
        model: str,
        image_url: str = "",
        duration: int = 5,
        resolution: str = "720p",
        ratio: str = "16:9",
        poll_interval: float = 5.0,
        timeout_sec: float = 900.0,
        api_key: str = "",
        generate_audio: bool = True,
        watermark: bool = False,
    ) -> Tuple[str, str, str]:
        api_key = _resolve_api_key(api_key)
        model = _validate_model(model, SEEDANCE_MODELS, "ModelTunnelSeedanceVideo")
        prompt = _validate_prompt(prompt)
        duration = _coerce_int(duration, "duration", minimum=4, maximum=15)
        resolution = str(resolution or "").strip().lower()
        if resolution not in SEEDANCE_RESOLUTIONS:
            raise ValueError(
                f"ModelTunnelSeedanceVideo: resolution must be one of "
                f"{', '.join(SEEDANCE_RESOLUTIONS)}; got {resolution!r}."
            )
        ratio = str(ratio or "").strip()
        if not ratio:
            raise ValueError("ModelTunnelSeedanceVideo: ratio must not be empty.")
        poll_interval = _coerce_positive_float(poll_interval, "poll_interval")
        timeout_sec = _coerce_positive_float(timeout_sec, "timeout_sec")
        image_url = str(image_url or "").strip()

        content: list[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        if image_url:
            content.append({"type": "image_url", "image_url": {"url": image_url}})

        payload: Dict[str, Any] = {
            "model": model,
            "content": content,
            "resolution": resolution,
            "ratio": ratio,
            "duration": duration,
            "generate_audio": bool(generate_audio),
            "watermark": bool(watermark),
        }
        data = _post_json(
            "Seedance task creation",
            _video_tasks_url(),
            api_key,
            payload,
            timeout=TASK_CREATE_TIMEOUT,
        )

        task_id = _extract_task_id(data)
        status = _normalize_status(data.get("status") or data.get("state"))
        video_url = _extract_video_url(data)

        if status in FAILURE_STATUSES:
            raise ModelTunnelTaskError(
                f"Seedance task {task_id or '(unknown id)'} ended with status '{status}': "
                f"{_task_error_detail(data)}.",
                task_id=task_id,
                status=status,
            )
        if video_url:
            return video_url, task_id, status or "succeeded"
        if not task_id:
            raise ModelTunnelError(
                "Seedance task creation returned neither a task id nor a video URL."
            )

        return _poll_video_task(
            context="Seedance",
            task_id=task_id,
            poll_url=_video_task_url(task_id),
            api_key=api_key,
            poll_interval=poll_interval,
            timeout_sec=timeout_sec,
            request_timeout=TASK_POLL_TIMEOUT,
        )


class ModelTunnelVeoVideo:
    """Generate a Veo 3.1 (Generate or Fast) video through ModelTunnel /v1/videos."""

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_url", "task_id", "status")
    FUNCTION = "generate"
    CATEGORY = "ModelTunnel/Video"
    DESCRIPTION = (
        "Call ModelTunnel's OpenAI-compatible video endpoint for Veo 3.1 Generate or Fast. "
        "Handles both direct video responses and queued tasks (GET /v1/videos/{id})."
    )
    SEARCH_ALIASES = ["modeltunnel", "veo", "veo 3.1", "text to video"]

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (
                    list(VEO_MODELS.keys()),
                    {"default": "veo-3.1-generate-001"},
                ),
            },
            "optional": {
                "duration": ("INT", {"default": 5, "min": 1, "max": 30, "step": 1}),
                "resolution": (list(VEO_RESOLUTIONS), {"default": "720p"}),
                "aspect_ratio": (list(VEO_ASPECT_RATIOS), {"default": "16:9"}),
                "poll_interval": (
                    "FLOAT",
                    {"default": 5.0, "min": 0.5, "max": 60.0, "step": 0.5},
                ),
                "timeout_sec": (
                    "INT",
                    {"default": 900, "min": 30, "max": 7200, "step": 30},
                ),
                "watermark": ("BOOLEAN", {"default": False}),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional. Falls back to the MODELTUNNEL_API_KEY environment variable.",
                    },
                ),
            },
        }

    def generate(
        self,
        prompt: str,
        model: str,
        duration: int = 5,
        resolution: str = "720p",
        aspect_ratio: str = "16:9",
        poll_interval: float = 5.0,
        timeout_sec: float = 900.0,
        watermark: bool = False,
        api_key: str = "",
    ) -> Tuple[str, str, str]:
        api_key = _resolve_api_key(api_key)
        model = _validate_model(model, VEO_MODELS, "ModelTunnelVeoVideo")
        prompt = _validate_prompt(prompt)
        duration = _coerce_int(duration, "duration", minimum=1, maximum=30)
        resolution = str(resolution or "").strip().lower()
        if resolution not in VEO_RESOLUTIONS:
            raise ValueError(
                f"ModelTunnelVeoVideo: resolution must be one of "
                f"{', '.join(VEO_RESOLUTIONS)}; got {resolution!r}."
            )
        aspect_ratio = str(aspect_ratio or "").strip()
        if not aspect_ratio:
            raise ValueError("ModelTunnelVeoVideo: aspect_ratio must not be empty.")
        poll_interval = _coerce_positive_float(poll_interval, "poll_interval")
        timeout_sec = _coerce_positive_float(timeout_sec, "timeout_sec")

        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "duration": duration,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "watermark": bool(watermark),
        }
        data = _post_json(
            "Veo video generation",
            _videos_url(),
            api_key,
            payload,
            timeout=VIDEO_CREATE_TIMEOUT,
        )

        task_id = _extract_task_id(data)
        status = _normalize_status(data.get("status") or data.get("state"))
        video_url = _extract_video_url(data)

        if status in FAILURE_STATUSES:
            raise ModelTunnelTaskError(
                f"Veo task {task_id or '(unknown id)'} ended with status '{status}': "
                f"{_task_error_detail(data)}.",
                task_id=task_id,
                status=status,
            )
        if video_url:
            return video_url, task_id, status or "succeeded"
        if not task_id:
            raise ModelTunnelError(
                "Veo video generation returned neither a task id nor a video URL."
            )

        return _poll_video_task(
            context="Veo",
            task_id=task_id,
            poll_url=_video_url(task_id),
            api_key=api_key,
            poll_interval=poll_interval,
            timeout_sec=timeout_sec,
            request_timeout=VIDEO_POLL_TIMEOUT,
        )


class ModelTunnelGPTImage:
    """Generate an image with GPT-Image 2.5 Flare/Sunburst or GPT-Image 2."""

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "cost_note")
    FUNCTION = "generate"
    CATEGORY = "ModelTunnel/Image"
    DESCRIPTION = (
        "Generate one image with GPT-Image 2.5 Flare, GPT-Image 2.5 Sunburst or GPT-Image 2. "
        "Billing is per token: $3.70/1M input and $22.20/1M output tokens (26% off)."
    )
    SEARCH_ALIASES = ["modeltunnel", "gpt image", "gpt-image", "text to image"]

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (
                    list(GPT_IMAGE_MODELS.keys()),
                    {"default": "gpt-image-2.5-flare"},
                ),
                "size": (list(GPT_IMAGE_SIZES), {"default": "1024x1024"}),
            },
            "optional": {
                "watermark": ("BOOLEAN", {"default": False}),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional. Falls back to the MODELTUNNEL_API_KEY environment variable.",
                    },
                ),
            },
        }

    def generate(
        self,
        prompt: str,
        model: str,
        size: str,
        watermark: bool = False,
        api_key: str = "",
    ) -> Tuple[Any, str]:
        api_key = _resolve_api_key(api_key)
        model = _validate_model(model, GPT_IMAGE_MODELS, "ModelTunnelGPTImage")
        prompt = _validate_prompt(prompt)
        size = str(size or "").strip()
        if not size:
            raise ValueError("ModelTunnelGPTImage: size must not be empty.")

        payload = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "n": 1,
            "watermark": bool(watermark),
        }
        data = _post_json(
            "GPT-Image generation",
            _images_url(),
            api_key,
            payload,
            timeout=IMAGE_REQUEST_TIMEOUT,
        )
        image = _decode_image_response(data, api_key)
        usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else None
        return image, _gpt_cost_note(model, usage)


NODE_CLASS_MAPPINGS: Dict[str, type] = {
    "ModelTunnelSeedreamImage": ModelTunnelSeedreamImage,
    "ModelTunnelSeedanceVideo": ModelTunnelSeedanceVideo,
    "ModelTunnelVeoVideo": ModelTunnelVeoVideo,
    "ModelTunnelGPTImage": ModelTunnelGPTImage,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "ModelTunnelSeedreamImage": "ModelTunnel Seedream Image",
    "ModelTunnelSeedanceVideo": "ModelTunnel Seedance Video",
    "ModelTunnelVeoVideo": "ModelTunnel Veo Video",
    "ModelTunnelGPTImage": "ModelTunnel GPT Image",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "ModelTunnelSeedreamImage",
    "ModelTunnelSeedanceVideo",
    "ModelTunnelVeoVideo",
    "ModelTunnelGPTImage",
    "ModelTunnelError",
    "ModelTunnelAPIError",
    "ModelTunnelTaskError",
    "ModelTunnelTimeoutError",
    "API_BASE",
]

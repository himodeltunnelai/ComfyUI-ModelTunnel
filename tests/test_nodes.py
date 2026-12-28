"""Unit tests for ComfyUI-ModelTunnel.

All HTTP traffic is mocked with ``unittest.mock``; no API key or credits are
required.  The tests do not import torch directly, so they keep working when
torch is unavailable (the image helper falls back to a NumPy array).
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import nodes  # noqa: E402  (path setup must happen first)


IMAGES_URL = "https://modeltunnel.ai/v1/images/generations"
TASKS_URL = "https://modeltunnel.ai/v1/contents/generations/tasks"
VIDEOS_URL = "https://modeltunnel.ai/v1/videos"

SEEDREAM_FLASH = "dola-seedream-5-0-flash-260915"
SEEDREAM_55 = "dola-seedream-5-5-261028"
SEEDREAM_PRO = "dola-seedream-5-0-pro-260628"
SEEDANCE_MINI = "dreamina-seedance-2-0-mini-260615"
SEEDANCE_FAST = "dreamina-seedance-2-0-fast-260128"
VEO_GENERATE = "veo-3.1-generate-001"
VEO_FAST = "veo-3.1-fast-generate-001"
GPT_FLARE = "gpt-image-2.5-flare"
GPT_SUNBURST = "gpt-image-2.5-sunburst"
GPT_2 = "gpt-image-2"


def make_png(width: int = 4, height: int = 3, color=(255, 0, 0)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


PNG_BYTES = make_png()
PNG_B64 = base64.b64encode(PNG_BYTES).decode("ascii")


def json_response(status_code: int = 200, payload=None, *, content: bytes = b"", text: str = ""):
    """Create a minimal response mock that behaves like a requests.Response."""
    response = Mock()
    response.status_code = status_code
    response.content = content
    response.text = text or (json.dumps(payload) if payload is not None else "")
    if payload is None:
        response.json.side_effect = ValueError("response has no JSON body")
    else:
        response.json.return_value = payload
    return response


class ModelTunnelTestCase(unittest.TestCase):
    def assert_comfy_image(self, image, width: int = 4, height: int = 3) -> None:
        self.assertEqual(tuple(image.shape), (1, height, width, 3))
        if nodes.torch is not None and hasattr(image, "detach"):
            self.assertIsInstance(image, nodes.torch.Tensor)
            self.assertEqual(image.dtype, nodes.torch.float32)
        else:
            self.assertIsInstance(image, np.ndarray)
            self.assertEqual(image.dtype, np.float32)
        self.assertAlmostEqual(float(image[0, 0, 0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(image[0, 0, 0, 1]), 0.0, places=6)

    def assert_post_call(self, mock_post, url: str, payload: dict, api_key: str, timeout: float):
        self.assertEqual(mock_post.call_count, 1)
        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], url)
        self.assertEqual(kwargs["json"], payload)
        self.assertEqual(kwargs["timeout"], timeout)
        self.assertEqual(kwargs["headers"]["Authorization"], f"Bearer {api_key}")
        self.assertEqual(kwargs["headers"]["Content-Type"], "application/json")

    def assert_get_call(self, mock_get, url: str, *, index: int = 0, timeout: float, api_key: str):
        args, kwargs = mock_get.call_args_list[index]
        self.assertEqual(args[0], url)
        self.assertEqual(kwargs["timeout"], timeout)
        self.assertEqual(kwargs["headers"]["Authorization"], f"Bearer {api_key}")


class TestSeedreamNode(ModelTunnelTestCase):
    def test_payload_and_url_image_with_env_key(self):
        post_response = json_response(payload={"data": [{"url": "https://cdn.example/flash.png"}]})
        download_response = json_response(content=PNG_BYTES)

        with patch.dict(os.environ, {"MODELTUNNEL_API_KEY": "env-secret"}, clear=True):
            with patch("nodes.requests.post", return_value=post_response) as mock_post:
                with patch("nodes.requests.get", return_value=download_response) as mock_get:
                    image, cost_note = nodes.ModelTunnelSeedreamImage().generate(
                        prompt="  a red product photo  ",
                        model=SEEDREAM_FLASH,
                        size="1024x1024",
                    )

        self.assert_post_call(
            mock_post,
            IMAGES_URL,
            {
                "model": SEEDREAM_FLASH,
                "prompt": "a red product photo",
                "size": "1024x1024",
                "n": 1,
                "watermark": False,
            },
            "env-secret",
            180,
        )
        mock_get.assert_called_once_with("https://cdn.example/flash.png", timeout=120)
        self.assert_comfy_image(image)
        for expected in ("$0.00954/image", "47% off", SEEDREAM_FLASH, "2848x1600", "no 4K", "1024x1024"):
            self.assertIn(expected, cost_note)

    def test_b64_response_is_decoded_without_download(self):
        post_response = json_response(payload={"data": [{"b64_json": PNG_B64}]})

        with patch("nodes.requests.post", return_value=post_response):
            with patch("nodes.requests.get") as mock_get:
                image, cost_note = nodes.ModelTunnelSeedreamImage().generate(
                    prompt="a red square",
                    model=SEEDREAM_FLASH,
                    size="1536x1536",
                    watermark=True,
                    api_key="explicit-key",
                )

        mock_get.assert_not_called()
        self.assert_comfy_image(image)
        self.assertIn("$0.00954/image", cost_note)

    def test_all_seedream_models_and_cost_tiers(self):
        cases = [
            (SEEDREAM_55, "1536x1536", "$0.015/image", "25% off", "<=1.5K"),
            (SEEDREAM_PRO, "1024x1024", "$0.0261/image", "42% off", "<=1.5K"),
            (SEEDREAM_55, "2048x2048", "above 1.5K", "25% off", "higher pixel tier"),
            (SEEDREAM_PRO, "2880x2880", "above 1.5K", "42% off", "higher pixel tier"),
        ]
        for model, size, price_text, discount_text, tier_text in cases:
            with self.subTest(model=model, size=size):
                post_response = json_response(payload={"data": [{"b64_json": PNG_B64}]})
                with patch("nodes.requests.post", return_value=post_response) as mock_post:
                    image, cost_note = nodes.ModelTunnelSeedreamImage().generate(
                        prompt="tier test",
                        model=model,
                        size=size,
                        api_key="key",
                    )
                self.assert_comfy_image(image)
                payload = mock_post.call_args.kwargs["json"]
                self.assertEqual(payload["model"], model)
                self.assertEqual(payload["size"], size)
                for expected in (price_text, discount_text, tier_text):
                    self.assertIn(expected, cost_note)

    def test_flash_rejects_4k_before_network_call(self):
        with patch("nodes.requests.post") as mock_post:
            with self.assertRaises(ValueError) as raised:
                nodes.ModelTunnelSeedreamImage().generate(
                    prompt="too large",
                    model=SEEDREAM_FLASH,
                    size="2880x2880",
                    api_key="key",
                )
        self.assertIn("no 4K", str(raised.exception))
        self.assertIn("2848x1600", str(raised.exception))
        mock_post.assert_not_called()

    def test_missing_api_key_raises_before_network_call(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch("nodes.requests.post") as mock_post:
                with self.assertRaises(ValueError) as raised:
                    nodes.ModelTunnelSeedreamImage().generate(
                        prompt="no key",
                        model=SEEDREAM_FLASH,
                        size="1024x1024",
                    )
        self.assertIn("MODELTUNNEL_API_KEY", str(raised.exception))
        mock_post.assert_not_called()

    def test_http_error_includes_status_and_api_message(self):
        post_response = json_response(
            status_code=402,
            payload={"error": {"message": "Insufficient balance", "type": "billing"}},
        )
        with patch("nodes.requests.post", return_value=post_response) as mock_post:
            with self.assertRaises(nodes.ModelTunnelAPIError) as raised:
                nodes.ModelTunnelSeedreamImage().generate(
                    prompt="no balance",
                    model=SEEDREAM_FLASH,
                    size="1024x1024",
                    api_key="key",
                )
        self.assertEqual(raised.exception.status_code, 402)
        self.assertIn("HTTP 402", str(raised.exception))
        self.assertIn("Insufficient balance", str(raised.exception))
        mock_post.assert_called_once()

    def test_request_exception_is_wrapped(self):
        import requests

        with patch("nodes.requests.post", side_effect=requests.ConnectionError("offline")):
            with self.assertRaises(nodes.ModelTunnelError) as raised:
                nodes.ModelTunnelSeedreamImage().generate(
                    prompt="network down",
                    model=SEEDREAM_FLASH,
                    size="1024x1024",
                    api_key="key",
                )
        self.assertIn("Seedream image generation", str(raised.exception))
        self.assertIn("offline", str(raised.exception))


class TestSeedanceNode(ModelTunnelTestCase):
    def test_payload_polling_and_success(self):
        create_response = json_response(payload={"id": "cgt-test-123"})
        running_response = json_response(
            payload={"id": "cgt-test-123", "status": "running", "usage": {}}
        )
        success_response = json_response(
            payload={
                "id": "cgt-test-123",
                "status": "succeeded",
                "content": {"video_url": "https://cdn.example/clip.mp4"},
                "usage": {"completion_tokens": 108900},
            }
        )

        with patch("nodes.requests.post", return_value=create_response) as mock_post:
            with patch(
                "nodes.requests.get", side_effect=[running_response, success_response]
            ) as mock_get:
                with patch("nodes.time.sleep") as mock_sleep:
                    result = nodes.ModelTunnelSeedanceVideo().generate(
                        prompt="A slow push-in on a ceramic cup",
                        model=SEEDANCE_MINI,
                        duration=5,
                        resolution="720p",
                        ratio="16:9",
                        poll_interval=0.01,
                        timeout_sec=30,
                        api_key="key",
                    )

        self.assertEqual(result, ("https://cdn.example/clip.mp4", "cgt-test-123", "succeeded"))
        self.assert_post_call(
            mock_post,
            TASKS_URL,
            {
                "model": SEEDANCE_MINI,
                "content": [{"type": "text", "text": "A slow push-in on a ceramic cup"}],
                "resolution": "720p",
                "ratio": "16:9",
                "duration": 5,
                "generate_audio": True,
                "watermark": False,
            },
            "key",
            60,
        )
        self.assertEqual(mock_get.call_count, 2)
        self.assert_get_call(mock_get, f"{TASKS_URL}/cgt-test-123", timeout=30, api_key="key")
        self.assert_get_call(
            mock_get, f"{TASKS_URL}/cgt-test-123", index=1, timeout=30, api_key="key"
        )
        mock_sleep.assert_called_once()
        self.assertAlmostEqual(mock_sleep.call_args.args[0], 0.01, places=6)

    def test_optional_image_url_and_fast_model_payload(self):
        create_response = json_response(payload={"id": "cgt-image-1"})
        success_response = json_response(
            payload={
                "status": "succeeded",
                "content": {"video_url": "https://cdn.example/image-clip.mp4"},
            }
        )

        with patch("nodes.requests.post", return_value=create_response) as mock_post:
            with patch("nodes.requests.get", return_value=success_response):
                with patch("nodes.time.sleep"):
                    result = nodes.ModelTunnelSeedanceVideo().generate(
                        prompt="Animate the product photo",
                        model=SEEDANCE_FAST,
                        image_url=" https://example.com/frame.png ",
                        duration=8,
                        resolution="480p",
                        ratio="adaptive",
                        generate_audio=False,
                        watermark=True,
                        api_key="key",
                    )

        self.assertEqual(result, ("https://cdn.example/image-clip.mp4", "cgt-image-1", "succeeded"))
        payload = mock_post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], SEEDANCE_FAST)
        self.assertEqual(payload["duration"], 8)
        self.assertEqual(payload["resolution"], "480p")
        self.assertEqual(payload["ratio"], "adaptive")
        self.assertFalse(payload["generate_audio"])
        self.assertTrue(payload["watermark"])
        self.assertEqual(
            payload["content"],
            [
                {"type": "text", "text": "Animate the product photo"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/frame.png"},
                },
            ],
        )

    def test_failed_task_raises_task_error_with_task_id(self):
        create_response = json_response(payload={"id": "cgt-failed-1"})
        failed_response = json_response(
            payload={
                "id": "cgt-failed-1",
                "status": "failed",
                "error": {"message": "content policy violation"},
            }
        )
        with patch("nodes.requests.post", return_value=create_response):
            with patch("nodes.requests.get", return_value=failed_response):
                with patch("nodes.time.sleep") as mock_sleep:
                    with self.assertRaises(nodes.ModelTunnelTaskError) as raised:
                        nodes.ModelTunnelSeedanceVideo().generate(
                            prompt="fails",
                            model=SEEDANCE_MINI,
                            poll_interval=0.01,
                            timeout_sec=10,
                            api_key="key",
                        )
        self.assertEqual(raised.exception.task_id, "cgt-failed-1")
        self.assertEqual(raised.exception.status, "failed")
        self.assertIn("content policy violation", str(raised.exception))
        self.assertIn("cgt-failed-1", str(raised.exception))
        mock_sleep.assert_not_called()

    def test_timeout_raises_timeout_with_task_id_and_status(self):
        create_response = json_response(payload={"id": "cgt-timeout-1"})
        running_response = json_response(payload={"status": "running"})
        with patch("nodes.requests.post", return_value=create_response):
            with patch("nodes.requests.get", return_value=running_response):
                with patch("nodes.time.monotonic", side_effect=[0.0, 5.0]):
                    with patch("nodes.time.sleep") as mock_sleep:
                        with self.assertRaises(nodes.ModelTunnelTimeoutError) as raised:
                            nodes.ModelTunnelSeedanceVideo().generate(
                                prompt="too slow",
                                model=SEEDANCE_MINI,
                                poll_interval=0.1,
                                timeout_sec=1.0,
                                api_key="key",
                            )
        self.assertEqual(raised.exception.task_id, "cgt-timeout-1")
        self.assertEqual(raised.exception.status, "running")
        self.assertIn("cgt-timeout-1", str(raised.exception))
        self.assertIn("do not create a duplicate task", str(raised.exception))
        mock_sleep.assert_not_called()

    def test_transient_poll_error_is_retried_then_succeeds(self):
        create_response = json_response(payload={"id": "cgt-retry-1"})
        error_response = json_response(
            status_code=503, payload={"error": {"message": "upstream unavailable"}}
        )
        success_response = json_response(
            payload={
                "status": "succeeded",
                "content": {"video_url": "https://cdn.example/retry.mp4"},
            }
        )
        with patch("nodes.requests.post", return_value=create_response):
            with patch(
                "nodes.requests.get", side_effect=[error_response, success_response]
            ) as mock_get:
                with patch("nodes.time.monotonic", side_effect=[0.0, 0.0]):
                    with patch("nodes.time.sleep") as mock_sleep:
                        result = nodes.ModelTunnelSeedanceVideo().generate(
                            prompt="transient",
                            model=SEEDANCE_MINI,
                            poll_interval=0.01,
                            timeout_sec=10,
                            api_key="key",
                        )
        self.assertEqual(result, ("https://cdn.example/retry.mp4", "cgt-retry-1", "succeeded"))
        self.assertEqual(mock_get.call_count, 2)
        mock_sleep.assert_called_once()

    def test_create_http_error_and_missing_task_id(self):
        quota_response = json_response(
            status_code=403,
            payload={"error": {"message": "insufficient_user_quota"}},
        )
        with patch("nodes.requests.post", return_value=quota_response):
            with self.assertRaises(nodes.ModelTunnelAPIError) as raised:
                nodes.ModelTunnelSeedanceVideo().generate(
                    prompt="no quota", model=SEEDANCE_MINI, api_key="key"
                )
        self.assertEqual(raised.exception.status_code, 403)
        self.assertIn("insufficient_user_quota", str(raised.exception))

        malformed_response = json_response(payload={"status": "queued"})
        with patch("nodes.requests.post", return_value=malformed_response):
            with patch("nodes.requests.get") as mock_get:
                with self.assertRaises(nodes.ModelTunnelError) as malformed:
                    nodes.ModelTunnelSeedanceVideo().generate(
                        prompt="missing id", model=SEEDANCE_MINI, api_key="key"
                    )
        self.assertIn("neither a task id nor a video URL", str(malformed.exception))
        mock_get.assert_not_called()

    def test_validation_errors_happen_before_network_call(self):
        node = nodes.ModelTunnelSeedanceVideo()
        bad_requests = [
            {"prompt": "x", "model": "unknown-model", "api_key": "key"},
            {"prompt": "", "model": SEEDANCE_MINI, "api_key": "key"},
            {"prompt": "x", "model": SEEDANCE_MINI, "duration": 2, "api_key": "key"},
            {"prompt": "x", "model": SEEDANCE_MINI, "resolution": "4k", "api_key": "key"},
            {"prompt": "x", "model": SEEDANCE_MINI, "poll_interval": 0, "api_key": "key"},
            {"prompt": "x", "model": SEEDANCE_MINI, "timeout_sec": -1, "api_key": "key"},
        ]
        with patch("nodes.requests.post") as mock_post:
            for kwargs in bad_requests:
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        node.generate(**kwargs)
        mock_post.assert_not_called()


class TestVeoNode(ModelTunnelTestCase):
    def test_queued_task_payload_and_polling(self):
        create_response = json_response(
            payload={"id": "video_abc", "object": "video", "status": "queued"}
        )
        running_response = json_response(
            payload={"id": "video_abc", "object": "video", "status": "in_progress"}
        )
        complete_response = json_response(
            payload={
                "id": "video_abc",
                "object": "video",
                "status": "completed",
                "video_url": "https://cdn.example/veo.mp4",
            }
        )
        with patch("nodes.requests.post", return_value=create_response) as mock_post:
            with patch(
                "nodes.requests.get", side_effect=[running_response, complete_response]
            ) as mock_get:
                with patch("nodes.time.sleep") as mock_sleep:
                    result = nodes.ModelTunnelVeoVideo().generate(
                        prompt="Waves on a black sand beach at sunset",
                        model=VEO_GENERATE,
                        duration=5,
                        resolution="720p",
                        aspect_ratio="16:9",
                        poll_interval=0.01,
                        timeout_sec=30,
                        api_key="key",
                    )

        self.assertEqual(result, ("https://cdn.example/veo.mp4", "video_abc", "completed"))
        self.assert_post_call(
            mock_post,
            VIDEOS_URL,
            {
                "model": VEO_GENERATE,
                "prompt": "Waves on a black sand beach at sunset",
                "duration": 5,
                "resolution": "720p",
                "aspect_ratio": "16:9",
                "watermark": False,
            },
            "key",
            180,
        )
        self.assertEqual(mock_get.call_count, 2)
        self.assert_get_call(mock_get, f"{VIDEOS_URL}/video_abc", timeout=60, api_key="key")
        self.assert_get_call(
            mock_get, f"{VIDEOS_URL}/video_abc", index=1, timeout=60, api_key="key"
        )
        mock_sleep.assert_called_once()

    def test_direct_video_response_skips_polling_and_supports_fast_model(self):
        create_response = json_response(
            payload={
                "id": "video_direct",
                "status": "succeeded",
                "video_url": "https://cdn.example/direct.mp4",
            }
        )
        with patch("nodes.requests.post", return_value=create_response) as mock_post:
            with patch("nodes.requests.get") as mock_get:
                result = nodes.ModelTunnelVeoVideo().generate(
                    prompt="Direct result",
                    model=VEO_FAST,
                    duration=8,
                    resolution="1080p",
                    aspect_ratio="9:16",
                    api_key="key",
                )
        self.assertEqual(result, ("https://cdn.example/direct.mp4", "video_direct", "succeeded"))
        self.assertEqual(mock_post.call_args.kwargs["json"]["model"], VEO_FAST)
        self.assertEqual(mock_post.call_args.kwargs["json"]["duration"], 8)
        self.assertEqual(mock_post.call_args.kwargs["json"]["resolution"], "1080p")
        self.assertEqual(mock_post.call_args.kwargs["json"]["aspect_ratio"], "9:16")
        mock_get.assert_not_called()

    def test_failed_veo_task_raises_task_error(self):
        create_response = json_response(payload={"id": "video_failed", "status": "queued"})
        failed_response = json_response(
            payload={
                "id": "video_failed",
                "status": "failed",
                "error": {"message": "safety filter blocked the prompt"},
            }
        )
        with patch("nodes.requests.post", return_value=create_response):
            with patch("nodes.requests.get", return_value=failed_response):
                with patch("nodes.time.sleep"):
                    with self.assertRaises(nodes.ModelTunnelTaskError) as raised:
                        nodes.ModelTunnelVeoVideo().generate(
                            prompt="bad prompt",
                            model=VEO_GENERATE,
                            poll_interval=0.01,
                            timeout_sec=10,
                            api_key="key",
                        )
        self.assertEqual(raised.exception.task_id, "video_failed")
        self.assertEqual(raised.exception.status, "failed")
        self.assertIn("safety filter blocked the prompt", str(raised.exception))

    def test_veo_http_error_is_wrapped(self):
        error_response = json_response(
            status_code=401, payload={"error": {"message": "Invalid API key"}}
        )
        with patch("nodes.requests.post", return_value=error_response):
            with self.assertRaises(nodes.ModelTunnelAPIError) as raised:
                nodes.ModelTunnelVeoVideo().generate(
                    prompt="unauthorized", model=VEO_GENERATE, api_key="bad-key"
                )
        self.assertEqual(raised.exception.status_code, 401)
        self.assertIn("Invalid API key", str(raised.exception))


class TestGPTImageNode(ModelTunnelTestCase):
    def test_payload_download_and_cost_note_from_usage(self):
        post_response = json_response(
            payload={
                "data": [{"url": "https://cdn.example/gpt.png"}],
                "usage": {"input_tokens": 1000, "output_tokens": 2000},
            }
        )
        download_response = json_response(content=PNG_BYTES)
        with patch("nodes.requests.post", return_value=post_response) as mock_post:
            with patch("nodes.requests.get", return_value=download_response) as mock_get:
                image, cost_note = nodes.ModelTunnelGPTImage().generate(
                    prompt="A red studio backdrop",
                    model=GPT_FLARE,
                    size="1024x1024",
                    watermark=False,
                    api_key="key",
                )

        self.assert_post_call(
            mock_post,
            IMAGES_URL,
            {
                "model": GPT_FLARE,
                "prompt": "A red studio backdrop",
                "size": "1024x1024",
                "n": 1,
                "watermark": False,
            },
            "key",
            180,
        )
        mock_get.assert_called_once_with("https://cdn.example/gpt.png", timeout=120)
        self.assert_comfy_image(image)
        for expected in (GPT_FLARE, "$3.70/1M input", "$22.20/1M output", "26% off", "1,000", "2,000", "0.04810"):
            self.assertIn(expected, cost_note)

    def test_all_gpt_models_accept_b64_response_and_static_note(self):
        expected_displays = {
            GPT_FLARE: "GPT-Image 2.5 Flare",
            GPT_SUNBURST: "GPT-Image 2.5 Sunburst",
            GPT_2: "GPT-Image 2",
        }
        for model, display in expected_displays.items():
            with self.subTest(model=model):
                post_response = json_response(payload={"data": [{"b64_json": PNG_B64}]})
                with patch("nodes.requests.post", return_value=post_response) as mock_post:
                    with patch("nodes.requests.get") as mock_get:
                        image, cost_note = nodes.ModelTunnelGPTImage().generate(
                            prompt="b64 test", model=model, size="1536x1024", api_key="key"
                        )
                mock_get.assert_not_called()
                self.assert_comfy_image(image)
                self.assertEqual(mock_post.call_args.kwargs["json"]["model"], model)
                self.assertIn(display, cost_note)
                self.assertIn("$3.70/1M input", cost_note)
                self.assertIn("$22.20/1M output", cost_note)
                self.assertIn("26% off", cost_note)
                self.assertIn("Actual cost depends", cost_note)

    def test_missing_key_and_http_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch("nodes.requests.post") as mock_post:
                with self.assertRaises(ValueError):
                    nodes.ModelTunnelGPTImage().generate(
                        prompt="no key", model=GPT_2, size="1024x1024"
                    )
        mock_post.assert_not_called()

        error_response = json_response(
            status_code=429, payload={"error": {"message": "Rate limit exceeded"}}
        )
        with patch("nodes.requests.post", return_value=error_response):
            with self.assertRaises(nodes.ModelTunnelAPIError) as raised:
                nodes.ModelTunnelGPTImage().generate(
                    prompt="rate limited", model=GPT_2, size="1024x1024", api_key="key"
                )
        self.assertEqual(raised.exception.status_code, 429)
        self.assertIn("Rate limit exceeded", str(raised.exception))


class TestMappingsAndPackage(ModelTunnelTestCase):
    def test_node_class_mappings_and_display_names(self):
        expected = {
            "ModelTunnelSeedreamImage": ("IMAGE", "STRING"),
            "ModelTunnelSeedanceVideo": ("STRING", "STRING", "STRING"),
            "ModelTunnelVeoVideo": ("STRING", "STRING", "STRING"),
            "ModelTunnelGPTImage": ("IMAGE", "STRING"),
        }
        self.assertEqual(set(nodes.NODE_CLASS_MAPPINGS), set(expected))
        self.assertEqual(set(nodes.NODE_DISPLAY_NAME_MAPPINGS), set(expected))
        for key, return_types in expected.items():
            cls = nodes.NODE_CLASS_MAPPINGS[key]
            self.assertIsInstance(cls, type)
            self.assertEqual(cls.RETURN_TYPES, return_types)
            self.assertEqual(cls.FUNCTION, "generate")
            self.assertTrue(callable(getattr(cls, cls.FUNCTION)))
            self.assertTrue(nodes.NODE_DISPLAY_NAME_MAPPINGS[key])
            input_types = cls.INPUT_TYPES()
            self.assertIn("required", input_types)
            self.assertIn("optional", input_types)

        seedream_inputs = nodes.ModelTunnelSeedreamImage.INPUT_TYPES()
        self.assertEqual(list(seedream_inputs["required"]), ["prompt", "model", "size"])
        self.assertEqual(list(seedream_inputs["optional"]), ["watermark", "api_key"])
        self.assertEqual(seedream_inputs["required"]["model"][0], list(nodes.SEEDREAM_MODELS))
        self.assertEqual(seedream_inputs["required"]["size"][0], nodes.SEEDREAM_SIZES)

        seedance_inputs = nodes.ModelTunnelSeedanceVideo.INPUT_TYPES()
        self.assertEqual(list(seedance_inputs["required"]), ["prompt", "model"])
        for name in (
            "image_url",
            "duration",
            "resolution",
            "ratio",
            "poll_interval",
            "timeout_sec",
            "api_key",
        ):
            self.assertIn(name, seedance_inputs["optional"])
        self.assertEqual(seedance_inputs["required"]["model"][0], list(nodes.SEEDANCE_MODELS))

        veo_inputs = nodes.ModelTunnelVeoVideo.INPUT_TYPES()
        self.assertEqual(veo_inputs["required"]["model"][0], list(nodes.VEO_MODELS))
        self.assertEqual(veo_inputs["required"]["model"][0], [VEO_GENERATE, VEO_FAST])

        gpt_inputs = nodes.ModelTunnelGPTImage.INPUT_TYPES()
        self.assertEqual(gpt_inputs["required"]["model"][0], list(nodes.GPT_IMAGE_MODELS))
        self.assertEqual(list(nodes.GPT_IMAGE_MODELS), [GPT_FLARE, GPT_SUNBURST, GPT_2])

    def test_package_init_exports_mappings(self):
        package_name = "_modeltunnel_test_package"
        for name in list(sys.modules):
            if name == package_name or name.startswith(package_name + "."):
                del sys.modules[name]

        package = types.ModuleType(package_name)
        package.__path__ = [str(ROOT)]
        sys.modules[package_name] = package
        spec = importlib.util.spec_from_file_location(
            f"{package_name}.__init__",
            ROOT / "__init__.py",
            submodule_search_locations=[str(ROOT)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            self.assertEqual(
                set(module.NODE_CLASS_MAPPINGS), set(nodes.NODE_CLASS_MAPPINGS)
            )
            self.assertEqual(
                set(module.NODE_DISPLAY_NAME_MAPPINGS),
                set(nodes.NODE_DISPLAY_NAME_MAPPINGS),
            )
            for key, cls in module.NODE_CLASS_MAPPINGS.items():
                self.assertEqual(cls.__name__, nodes.NODE_CLASS_MAPPINGS[key].__name__)
        finally:
            for name in list(sys.modules):
                if name == package_name or name.startswith(package_name + "."):
                    del sys.modules[name]

    def test_image_helper_falls_back_to_numpy_when_torch_is_unavailable(self):
        original_torch = nodes.torch
        nodes.torch = None
        try:
            image = nodes._bytes_to_comfy_image(PNG_BYTES)
            self.assertIsInstance(image, np.ndarray)
            self.assertEqual(image.shape, (1, 3, 4, 3))
            self.assertEqual(image.dtype, np.float32)
            self.assertAlmostEqual(float(image[0, 0, 0, 0]), 1.0, places=6)
        finally:
            nodes.torch = original_torch

    def test_metadata_files_are_valid(self):
        try:
            import tomllib
        except ImportError:  # pragma: no cover - Python 3.9/3.10
            self.skipTest("tomllib is only available on Python 3.11+")

        with open(ROOT / "pyproject.toml", "rb") as handle:
            metadata = tomllib.load(handle)
        project = metadata["project"]
        self.assertEqual(project["name"], "modeltunnel-nodes")
        self.assertEqual(project["version"], nodes.PLUGIN_VERSION)
        self.assertEqual(project["authors"], [{"name": "ModelTunnel", "email": "hi@modeltunnel.ai"}])
        self.assertEqual(project["license"], {"file": "LICENSE"})
        self.assertEqual(metadata["tool"]["comfy"]["PublisherId"], "modeltunnel")
        self.assertEqual(metadata["tool"]["comfy"]["DisplayName"], "ComfyUI ModelTunnel")

        requirements = [
            line.strip()
            for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(requirements, ["requests", "pillow", "numpy", "torch"])
        license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", license_text)
        self.assertIn("2026 ModelTunnel", license_text)

    def test_readme_contains_offer_disclosure_and_verified_pricing(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        required_text = [
            "2026-12-28",
            "$0.50 free trial (~52 Seedream 5.0 Flash images) + $1 bonus on $10+ top-up",
            "https://modeltunnel.ai/chat?ref=G2PC6AE4&ch=gh_comfyui",
            "Disclosure",
            "披露声明",
            "简体中文",
            "$0.00954",
            "47% off",
            "no 4K",
            "$0.015",
            "25% off",
            "$0.0261",
            "42% off",
            "$1.68",
            "52% off",
            "$3.248",
            "$0.18",
            "$0.35",
            "$0.16",
            "$0.08",
            "20% off",
            "$3.70",
            "$22.20",
            "26% off",
            "no audio/video input",
        ]
        for expected in required_text:
            with self.subTest(expected=expected):
                self.assertIn(expected, readme)

    def test_example_workflows_are_valid_comfyui_json(self):
        for filename in ("seedream_flash_batch.json", "seedance_mini_draft.json"):
            with self.subTest(filename=filename):
                path = ROOT / "examples" / filename
                workflow = json.loads(path.read_text(encoding="utf-8"))
                for key in ("nodes", "links", "last_node_id", "last_link_id", "version"):
                    self.assertIn(key, workflow)

                nodes_by_id = {}
                for node in workflow["nodes"]:
                    self.assertNotIn(node["id"], nodes_by_id)
                    nodes_by_id[node["id"]] = node
                self.assertGreaterEqual(workflow["last_node_id"], max(nodes_by_id))

                links_by_id = {}
                for link in workflow["links"]:
                    self.assertEqual(len(link), 6)
                    link_id, origin_id, origin_slot, target_id, target_slot, link_type = link
                    self.assertNotIn(link_id, links_by_id)
                    self.assertGreaterEqual(workflow["last_link_id"], link_id)
                    origin = nodes_by_id[origin_id]
                    target = nodes_by_id[target_id]
                    self.assertLess(origin_slot, len(origin.get("outputs", [])))
                    self.assertLess(target_slot, len(target.get("inputs", [])))
                    output = origin["outputs"][origin_slot]
                    input_slot = target["inputs"][target_slot]
                    self.assertEqual(output["type"], link_type)
                    self.assertIn(input_slot["type"], (link_type, "*"))
                    self.assertIn(link_id, output.get("links") or [])
                    self.assertEqual(input_slot["link"], link_id)
                    links_by_id[link_id] = link

                for node in workflow["nodes"]:
                    for slot_index, output in enumerate(node.get("outputs", [])):
                        for link_id in output.get("links") or []:
                            self.assertIn(link_id, links_by_id)
                            link = links_by_id[link_id]
                            self.assertEqual(link[1], node["id"])
                            self.assertEqual(link[2], slot_index)

                    node_type = node["type"]
                    if node_type in nodes.NODE_CLASS_MAPPINGS:
                        cls = nodes.NODE_CLASS_MAPPINGS[node_type]
                        input_types = cls.INPUT_TYPES()
                        widget_names = list(input_types["required"]) + list(
                            input_types.get("optional", {})
                        )
                        widgets = node.get("widgets_values", [])
                        self.assertEqual(
                            len(widgets),
                            len(widget_names),
                            f"{node_type} widget count does not match INPUT_TYPES",
                        )
                        for name, value in zip(widget_names, widgets):
                            spec = input_types["required"].get(
                                name, input_types.get("optional", {}).get(name)
                            )
                            if isinstance(spec[0], list):
                                self.assertIn(value, spec[0])

                if filename == "seedream_flash_batch.json":
                    generator_nodes = [
                        n for n in workflow["nodes"] if n["type"] == "ModelTunnelSeedreamImage"
                    ]
                    self.assertEqual(len(generator_nodes), 3)
                    for node in generator_nodes:
                        self.assertEqual(node["widgets_values"][1], SEEDREAM_FLASH)
                        self.assertNotEqual(node["widgets_values"][2], "2880x2880")
                else:
                    generator_nodes = [
                        n for n in workflow["nodes"] if n["type"] == "ModelTunnelSeedanceVideo"
                    ]
                    self.assertEqual(len(generator_nodes), 1)
                    self.assertEqual(generator_nodes[0]["widgets_values"][1], SEEDANCE_MINI)
                    target_types = {nodes_by_id[link[3]]["type"] for link in workflow["links"]}
                    self.assertIn("PreviewAny", target_types)


if __name__ == "__main__":
    unittest.main()

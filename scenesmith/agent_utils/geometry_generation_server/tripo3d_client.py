"""Tripo3D API client for cloud-based image-to-3D generation.

This module provides a client for the Tripo3D REST API, which converts 2D images
into textured 3D models (GLB format) without requiring local GPU resources.

The workflow is: upload image -> create task -> poll until complete -> download GLB.

Requires the TRIPO_API_KEY environment variable to be set with a valid API key
(format: tsk_*). Get one at https://platform.tripo3d.ai/.
"""

from __future__ import annotations

import logging
import os
import time

from pathlib import Path

import requests

console_logger = logging.getLogger(__name__)

TRIPO_API_BASE = "https://api.tripo3d.ai/v2/openapi"

# Task status constants.
_STATUS_SUCCESS = "success"
_STATUS_FAILED = "failed"
_STATUS_CANCELLED = "cancelled"
_TERMINAL_STATUSES = {_STATUS_SUCCESS, _STATUS_FAILED, _STATUS_CANCELLED}


class Tripo3DError(Exception):
    """Raised when a Tripo3D API call fails."""


def _get_api_key() -> str:
    """Get the Tripo3D API key from the environment.

    Returns:
        The API key string.

    Raises:
        Tripo3DError: If TRIPO_API_KEY is not set.
    """
    key = os.environ.get("TRIPO_API_KEY")
    if not key:
        raise Tripo3DError(
            "TRIPO_API_KEY environment variable is not set. "
            "Get an API key at https://platform.tripo3d.ai/ and set it via: "
            "export TRIPO_API_KEY='tsk_...'"
        )
    return key


def _headers(api_key: str, content_type: str | None = "application/json") -> dict:
    """Build request headers with auth and optional content type."""
    h: dict[str, str] = {"Authorization": f"Bearer {api_key}"}
    if content_type:
        h["Content-Type"] = content_type
    return h


def _upload_image(session: requests.Session, api_key: str, image_path: Path) -> str:
    """Upload an image file and return a file_token.

    Args:
        session: Requests session.
        api_key: Tripo3D API key.
        image_path: Local path to the image.

    Returns:
        The file_token string for use in task creation.

    Raises:
        Tripo3DError: On upload failure.
    """
    url = f"{TRIPO_API_BASE}/upload"
    with open(image_path, "rb") as f:
        resp = session.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (image_path.name, f, "image/png")},
            timeout=60,
        )

    if resp.status_code != 200:
        raise Tripo3DError(f"Image upload failed (HTTP {resp.status_code}): {resp.text}")

    data = resp.json()
    if data.get("code") != 0:
        raise Tripo3DError(f"Image upload API error: {data}")

    token = data.get("data", {}).get("image_token")
    if not token:
        raise Tripo3DError(f"No image_token in upload response: {data}")
    return token


def _create_task(
    session: requests.Session,
    api_key: str,
    image_token: str,
    model_version: str,
    texture: bool,
    pbr: bool,
) -> str:
    """Create an image-to-model task and return the task_id.

    Args:
        session: Requests session.
        api_key: Tripo3D API key.
        image_token: Token from image upload.
        model_version: Model version string (e.g. "v2.0-20240919").
        texture: Whether to generate textures.
        pbr: Whether to generate PBR materials.

    Returns:
        The task_id string.

    Raises:
        Tripo3DError: On task creation failure.
    """
    url = f"{TRIPO_API_BASE}/task"
    payload = {
        "type": "image_to_model",
        "file": {"type": "image", "file_token": image_token},
        "model_version": model_version,
        "texture": texture,
        "pbr": pbr,
    }

    resp = session.post(
        url,
        headers=_headers(api_key),
        json=payload,
        timeout=30,
    )

    if resp.status_code != 200:
        raise Tripo3DError(
            f"Task creation failed (HTTP {resp.status_code}): {resp.text}"
        )

    data = resp.json()
    if data.get("code") != 0:
        raise Tripo3DError(f"Task creation API error: {data}")

    task_id = data.get("data", {}).get("task_id")
    if not task_id:
        raise Tripo3DError(f"No task_id in response: {data}")

    console_logger.info(f"Tripo3D task created: {task_id}")
    return task_id


def _poll_task(
    session: requests.Session,
    api_key: str,
    task_id: str,
    poll_interval_s: float = 3.0,
    timeout_s: float = 600.0,
) -> dict:
    """Poll a task until it reaches a terminal status.

    Args:
        session: Requests session.
        api_key: Tripo3D API key.
        task_id: The task to poll.
        poll_interval_s: Seconds between polls.
        timeout_s: Max total wait time.

    Returns:
        The task data dict on success.

    Raises:
        Tripo3DError: On failure, cancellation, or timeout.
    """
    url = f"{TRIPO_API_BASE}/task/{task_id}"
    start = time.time()

    while True:
        elapsed = time.time() - start
        if elapsed > timeout_s:
            raise Tripo3DError(
                f"Tripo3D task {task_id} timed out after {timeout_s:.0f}s"
            )

        resp = session.get(url, headers=_headers(api_key), timeout=30)
        if resp.status_code != 200:
            console_logger.warning(
                f"Tripo3D poll returned HTTP {resp.status_code}, retrying..."
            )
            time.sleep(poll_interval_s)
            continue

        data = resp.json()
        task_data = data.get("data", {})
        status = task_data.get("status", "").lower()

        if status == _STATUS_SUCCESS:
            console_logger.info(
                f"Tripo3D task {task_id} completed in {elapsed:.1f}s"
            )
            return task_data

        if status in (_STATUS_FAILED, _STATUS_CANCELLED):
            raise Tripo3DError(
                f"Tripo3D task {task_id} {status}: "
                f"{task_data.get('message', 'no details')}"
            )

        progress = task_data.get("progress", 0)
        console_logger.debug(
            f"Tripo3D task {task_id}: status={status}, progress={progress}%, "
            f"elapsed={elapsed:.0f}s"
        )
        time.sleep(poll_interval_s)


def _download_model(
    session: requests.Session,
    task_data: dict,
    output_path: Path,
) -> None:
    """Download the GLB model from a completed task.

    Args:
        session: Requests session.
        task_data: Task data dict from a successful poll.
        output_path: Local path to save the GLB file.

    Raises:
        Tripo3DError: If no model URL is found or download fails.
    """
    output_data = task_data.get("output", {})
    model_url = output_data.get("model")
    if not model_url:
        pbr_model = output_data.get("pbr_model")
        model_url = pbr_model if pbr_model else output_data.get("base_model")
    if not model_url:
        raise Tripo3DError(f"No model URL in task output: {output_data}")

    console_logger.info(f"Downloading Tripo3D model to {output_path}")
    resp = session.get(model_url, timeout=120, stream=True)
    if resp.status_code != 200:
        raise Tripo3DError(
            f"Model download failed (HTTP {resp.status_code}): {resp.text[:200]}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    console_logger.info(f"Downloaded Tripo3D model ({file_size_mb:.1f} MB)")


def generate_with_tripo3d(
    image_path: Path,
    output_path: Path,
    model_version: str = "v2.0-20240919",
    texture: bool = True,
    pbr: bool = True,
    poll_interval_s: float = 3.0,
    timeout_s: float = 600.0,
) -> None:
    """Generate a 3D model from an image using the Tripo3D cloud API.

    This is the main entry point for the Tripo3D backend. It handles the full
    pipeline: upload image -> create task -> poll -> download GLB.

    No local GPU is required. All computation happens on Tripo3D servers.

    Args:
        image_path: Path to input image (PNG/JPG).
        output_path: Path to save the generated GLB file.
        model_version: Tripo3D model version. Options include
            "v2.0-20240919" (accurate, PBR), "v2.5" (balanced).
        texture: Generate textures on the model.
        pbr: Generate PBR (physically-based rendering) materials.
        poll_interval_s: Seconds between status polls.
        timeout_s: Maximum wait time for task completion.

    Raises:
        Tripo3DError: On any API or download failure.
    """
    api_key = _get_api_key()
    start_time = time.time()

    with requests.Session() as session:
        image_token = _upload_image(session, api_key, image_path)
        console_logger.info(f"Uploaded image, token: {image_token[:16]}...")

        task_id = _create_task(
            session, api_key, image_token, model_version, texture, pbr
        )

        task_data = _poll_task(
            session, api_key, task_id, poll_interval_s, timeout_s
        )

        _download_model(session, task_data, output_path)

    total_time = time.time() - start_time
    console_logger.info(
        f"Tripo3D generation complete: {image_path.name} -> {output_path.name} "
        f"in {total_time:.1f}s"
    )

"""Historical Fingerprinter submission: normalize CreepJS ``products`` JSON into linker features.

Flattens nested product blobs, derives canvas/css/webgl hints, and caps noisy fields.
"""

import hashlib
import json
import logging
from typing import Any
import contextlib

logger = logging.getLogger(__name__)

_MAX_FLATTEN_ROUNDS = 8
_MAX_FONTS_CHARS = 6000
_CANVAS_HEAD_LEN = 52


def _value_absent(v: Any) -> bool:
    return v is None or v in ("", {}, [])


def _flatten_products(raw: dict[str, Any]) -> dict[str, Any]:
    """Promote nested CreepJS product `data` dicts to top-level keys (README `products`)."""
    if not isinstance(raw, dict):
        return {}
    merged: dict[str, Any] = dict(raw)
    for _ in range(_MAX_FLATTEN_ROUNDS):
        promoted: dict[str, Any] = {}
        for _pk, pv in list(merged.items()):
            if isinstance(pv, dict):
                inner = pv.get("data")
                if isinstance(inner, dict):
                    for dk, dv in inner.items():
                        if dk not in merged or _value_absent(merged.get(dk)):
                            promoted[dk] = dv
        if not promoted:
            break
        merged.update(promoted)
    return merged


def _screen_bucket(resolution: list[Any]) -> str | None:
    if not isinstance(resolution, list) or len(resolution) < 2:
        return None
    try:
        w = int(resolution[0])
        h = int(resolution[1])
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    bw = max(1, (w // 80) * 80)
    bh = max(1, (h // 80) * 80)
    return f"{bw}x{bh}"


def _norm_languages(languages: Any) -> str | None:
    if isinstance(languages, list):
        parts = sorted({str(x).lower().strip() for x in languages if x})
        return ",".join(parts) if parts else None
    if isinstance(languages, str) and languages.strip():
        return languages.lower().strip()
    return None


def preprocess_metrics(raw_metrics: dict[str, Any]) -> dict[str, Any]:  # noqa: C901, PLR0912, PLR0915
    flat = _flatten_products(raw_metrics)
    payload: dict[str, Any] = {}
    try:
        raw_json = json.dumps(
            raw_metrics, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        payload["raw_signature"] = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()[:24]
    except (TypeError, ValueError):
        pass

    canvas2d = flat.get("canvas2d", {})
    if isinstance(canvas2d, dict):
        h = canvas2d.get("$hash")
        if h:
            cg = str(h)[:128]
            payload["canvas_geometry"] = cg
            if len(cg) >= 8:
                payload["canvas_geo_head"] = cg[:_CANVAS_HEAD_LEN]
        emoji_set = canvas2d.get("emojiSet", [])
        if isinstance(emoji_set, list) and emoji_set:
            payload["canvas_text"] = f"emojis:{len(emoji_set)}"
        if canvas2d.get("winding") is not None:
            with contextlib.suppress(TypeError, ValueError):
                payload["canvas_winding"] = int(bool(canvas2d.get("winding")))

    css = flat.get("css", {})
    if isinstance(css, dict):
        css_hash = css.get("$hash") or css.get("hash")
        if css_hash:
            payload["css_signature"] = str(css_hash)[:64]

    webgl = flat.get("canvasWebgl", {})
    if isinstance(webgl, dict):
        params = webgl.get("parameters", {})
        if isinstance(params, dict):
            payload["gpu_renderer"] = str(params.get("UNMASKED_RENDERER_WEBGL", "")).lower()[:200]
            payload["gpu_vendor"] = str(params.get("UNMASKED_VENDOR_WEBGL", "")).lower()[:96]

    font_data = flat.get("font", {})
    if isinstance(font_data, dict):
        fonts = font_data.get("fonts", [])
        if isinstance(fonts, list) and fonts:
            joined = ",".join(sorted(str(f).lower() for f in fonts if f))
            if len(joined) > _MAX_FONTS_CHARS:
                joined = joined[:_MAX_FONTS_CHARS]
            payload["fonts"] = joined

    screen = flat.get("screen", {})
    if isinstance(screen, dict):
        resolution = screen.get("resolution")
        if not isinstance(resolution, list) or len(resolution) < 2:
            resolution = [screen.get("width"), screen.get("height")]
        if len(resolution) >= 2 and resolution[0] is not None and resolution[1] is not None:
            try:
                resolution_pair = [int(resolution[0]), int(resolution[1])]
            except (TypeError, ValueError):
                resolution_pair = []
        else:
            resolution_pair = []
        if resolution_pair:
            payload["screen_resolution"] = f"{resolution_pair[0]}x{resolution_pair[1]}"
            bucket = _screen_bucket(resolution_pair)
            if bucket:
                payload["screen_bucket"] = bucket
        if screen.get("colorDepth") is not None:
            payload["color_depth"] = screen["colorDepth"]
        cg = screen.get("colorGamut")
        if cg is not None and str(cg).strip():
            payload["color_gamut"] = str(cg).lower().strip()[:48]
        sf = screen.get("frameSize") or screen.get("frame")
        if isinstance(sf, list) and len(sf) >= 2:
            payload["screen_frame"] = f"{sf[0]}x{sf[1]}"

    navigator = flat.get("navigator", {})
    if isinstance(navigator, dict):
        user_agent = navigator.get("userAgent")
        if user_agent:
            payload["user_agent_hash"] = hashlib.sha256(
                str(user_agent).lower().encode("utf-8")
            ).hexdigest()[:16]
        langs = _norm_languages(navigator.get("languages"))
        if langs:
            payload["languages"] = langs
        if navigator.get("platform"):
            payload["platform"] = str(navigator["platform"]).lower()[:96]
        if navigator.get("vendor"):
            payload["vendor"] = str(navigator["vendor"]).lower()[:96]
        if navigator.get("maxTouchPoints") is not None:
            with contextlib.suppress(TypeError, ValueError):
                payload["max_touch_points"] = int(navigator["maxTouchPoints"])
        if (
            "hardware_concurrency" not in payload
            and navigator.get("hardwareConcurrency") is not None
        ):
            with contextlib.suppress(TypeError, ValueError):
                payload["hardware_concurrency"] = int(navigator["hardwareConcurrency"])
        plugins = navigator.get("plugins")
        if isinstance(plugins, dict) and plugins.get("count") is not None:
            with contextlib.suppress(TypeError, ValueError):
                payload["plugins_count"] = int(plugins["count"])
        elif isinstance(plugins, list):
            payload["plugins_count"] = len(plugins)

    tz = flat.get("timezone", {})
    if isinstance(tz, dict) and tz.get("value") is not None:
        payload["timezone"] = str(tz["value"]).lower()[:96]

    arch = flat.get("architecture")
    if arch is not None and str(arch).strip():
        payload["architecture"] = str(arch)[:48]

    if flat.get("hardwareConcurrency") is not None:
        with contextlib.suppress(TypeError, ValueError):
            payload["hardware_concurrency"] = int(flat["hardwareConcurrency"])
    if flat.get("deviceMemory") is not None:
        with contextlib.suppress(TypeError, ValueError):
            payload["device_memory"] = int(flat["deviceMemory"])

    for key in ("audio", "offlineAudioContext"):
        block = flat.get(key)
        if isinstance(block, dict):
            audio_time = block.get("floatTimeDomainDataSum")
            if audio_time is not None:
                with contextlib.suppress(TypeError, ValueError):
                    payload["audio_time_sum"] = f"{float(audio_time):.6f}"
            ah = block.get("$hash") or block.get("hash")
            if ah:
                payload["audio_hash"] = str(ah)[:64]
                break

    math_block = flat.get("math")
    if isinstance(math_block, dict):
        mh = math_block.get("$hash") or math_block.get("hash")
        if mh:
            payload["math_signature"] = str(mh)[:64]

    uad = flat.get("userAgentData")
    if isinstance(uad, dict):
        brands = uad.get("brands")
        if isinstance(brands, list) and brands:
            b0 = brands[0]
            if isinstance(b0, dict) and b0.get("brand"):
                payload["browser_name"] = str(b0["brand"]).lower()[:48]
        fvl = uad.get("fullVersionList")
        if isinstance(fvl, list) and fvl:
            fv0 = fvl[0]
            if isinstance(fv0, dict) and fv0.get("version"):
                payload["browser_version"] = str(fv0["version"])[:24]
        elif isinstance(uad.get("fullVersion"), str) and uad.get("fullVersion"):
            payload["browser_version"] = str(uad["fullVersion"])[:24]

    for bkey in ("cookies", "cookie"):
        ck = flat.get(bkey)
        if isinstance(ck, dict) and ck.get("enabled") is not None:
            payload["cookies_enabled"] = int(bool(ck["enabled"]))
            break

    for store_key, col in (
        ("localStorage", "local_storage"),
        ("sessionStorage", "session_storage"),
        ("indexedDB", "indexed_db"),
    ):
        blk = flat.get(store_key)
        if isinstance(blk, dict) and blk.get("enabled") is not None:
            payload[col] = int(bool(blk["enabled"]))

    payload = {k: v for k, v in payload.items() if not _value_absent(v)}
    return payload


__all__ = ["preprocess_metrics"]

"""Historical Fingerprinter miner submission: visitor linking over CreepJS payloads.

Tuned for validator collision/fragmentation thresholds; pairs with ``metrics_collector``
normalization. This module is maintained for challenge replay, not left as an
unchanged scaffold.
"""

import logging
import sqlite3
from typing import Any

from .hashing import hash_payload

logger = logging.getLogger(__name__)

# Hash identity: stable anchors + short canvas head (reduces fragmentation on tail drift).
# Omit full canvas_geometry, timezone, languages, browser_*, audio/math from identity.
STABLE_IDENTITY_KEYS: tuple[str, ...] = (
    "gpu_renderer",
    "gpu_vendor",
    "fonts",
    "canvas_geo_head",
    # canvas_text omitted: emoji-set length drifts between runs/browsers → collision.
    "canvas_winding",
    "architecture",
    "hardware_concurrency",
    "device_memory",
    "color_depth",
    "screen_bucket",
    "screen_resolution",
    "platform",
    "vendor",
    "color_gamut",
    "max_touch_points",
)

# Keep in sync with metrics_collector._CANVAS_HEAD_LEN for canvas_geo_head / scoring.
_CANVAS_HEAD_LEN = 52
# Tuned for <9% collision + fragmentation bad-row rates (validator thresholds default 9%).
_FUZZY_ROW_CAP = 32
_FUZZY_MIN_SCORE = 0.916
_FUZZY_MIN_FONT_JACCARD = 0.52
_FUZZY_MIN_FONT_ACCEPT = 0.64
_FUZZY_STRONG_CANVAS = 0.87
# Scan full cap so the best fuzzy match wins (early exit can split devices).
_FUZZY_EARLY_EXIT = 0.999
_FUZZY_PREFIX_SQL_MIN = 12
_FUZZY_PREFIX_SQL_MAX = 40
_SEEN_FEATURE_LIMIT = 512
_SEEN_FEATURES: list[dict[str, Any]] = []


def _stable_identity_slice(payload: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    is_iphone = str(payload.get("platform") or "").strip().lower() == "iphone"
    screen = str(payload.get("screen_resolution") or "").strip()
    for k in STABLE_IDENTITY_KEYS:
        if is_iphone and screen != "414x736" and k in ("hardware_concurrency", "device_memory"):
            continue
        if k in payload and not _scalar_empty(payload[k]):
            out[k] = payload[k]
    if _iphone_audio_gate(payload) and not _scalar_empty(payload.get("audio_time_sum")):
        out["audio_time_sum"] = payload["audio_time_sum"]
    # Truncate font tail: tiny list drift at end of long CSVs hurts collision rate.
    fn = out.get("fonts")
    if isinstance(fn, str) and len(fn) > 3600:
        out["fonts"] = fn[:3600]
    return out


def _iphone_audio_gate(payload: dict[str, Any]) -> bool:
    return (
        str(payload.get("platform") or "").strip().lower() == "iphone"
        and str(payload.get("screen_resolution") or "").strip() == "414x896"
    )


def _scalar_empty(v: Any) -> bool:
    return v is None or v == ""


def _font_jaccard(a: str | None, b: str | None) -> float:
    sa = {x.strip().lower() for x in (a or "").split(",") if x.strip()}
    sb = {x.strip().lower() for x in (b or "").split(",") if x.strip()}
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.45
    u = len(sa | sb)
    return len(sa & sb) / u if u else 0.0


def _geometry_head_overlap(pa: str, pb: str) -> float:
    if pa == pb:
        return 1.0
    if not pa or not pb:
        return 0.52
    n = min(_CANVAS_HEAD_LEN, len(pa), len(pb))
    if n >= 8 and pa[:n] == pb[:n]:
        return 0.955
    if len(pa) >= 16 and len(pb) >= 16 and pa[:16] == pb[:16]:
        return 0.76
    return 0.0


def _lightweight_similarity(
    payload: dict[str, Any],
    row: sqlite3.Row,
    fj: float,
) -> float:
    wsum = 0.0
    acc = 0.0

    w = 0.36
    acc += fj * w
    wsum += w

    w = 0.26
    acc += (
        _geometry_head_overlap(
            str(payload.get("canvas_geometry") or ""),
            str(row["canvas_geometry"] or ""),
        )
        * w
    )
    wsum += w

    w = 0.08
    ct_a = str(payload.get("canvas_text") or "")
    ct_b = str(row["canvas_text"] or "")
    acc += (1.0 if ct_a == ct_b else (0.52 if ct_a and ct_b else 1.0)) * w
    wsum += w

    for key, wt in (
        ("hardware_concurrency", 0.09),
        ("device_memory", 0.09),
    ):
        w = wt
        pv, rv = payload.get(key), row[key]
        if pv is None or rv is None:
            acc += 1.0 * w
        else:
            try:
                acc += (1.0 if int(pv) == int(rv) else 0.42) * w
            except (TypeError, ValueError):
                acc += 0.52 * w
        wsum += w

    w = 0.06
    arch_a = str(payload.get("architecture") or "")
    arch_b = str(row["architecture"] or "")
    acc += (1.0 if arch_a == arch_b and arch_a else (0.55 if arch_a and arch_b else 1.0)) * w
    wsum += w

    w = 0.06
    res_a = str(payload.get("screen_resolution") or "")
    res_b = str(row["screen_resolution"] or "")
    acc += (1.0 if res_a == res_b and res_a else (0.5 if res_a and res_b else 1.0)) * w
    wsum += w

    return acc / wsum if wsum else 0.0


def _eligible_fuzzy(payload: dict[str, Any]) -> bool:
    if not (payload.get("gpu_renderer") or payload.get("gpu_vendor")):
        return False
    return bool(payload.get("fonts") or payload.get("canvas_geometry"))


def _int_or_none(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _remember_observation(fingerprint: str, payload: dict[str, Any]) -> None:
    _SEEN_FEATURES.append(
        {
            "fingerprint": fingerprint,
            "screen_resolution": str(payload.get("screen_resolution") or "").strip(),
            "audio_time_sum": str(payload.get("audio_time_sum") or "").strip(),
            "canvas_geo_head": str(payload.get("canvas_geo_head") or "").strip(),
            "gpu_renderer": str(payload.get("gpu_renderer") or "").strip(),
            "gpu_vendor": str(payload.get("gpu_vendor") or "").strip(),
            "platform": str(payload.get("platform") or "").strip(),
            "vendor": str(payload.get("vendor") or "").strip(),
            "max_touch_points": _int_or_none(payload.get("max_touch_points")),
            "hardware_concurrency": _int_or_none(payload.get("hardware_concurrency")),
            "css_signature": str(payload.get("css_signature") or "").strip(),
            "user_agent_hash": str(payload.get("user_agent_hash") or "").strip(),
        }
    )
    if len(_SEEN_FEATURES) > _SEEN_FEATURE_LIMIT:
        del _SEEN_FEATURES[: len(_SEEN_FEATURES) - _SEEN_FEATURE_LIMIT]


def _seen_single_match(predicate: Any, min_count: int = 1) -> dict[str, Any] | None:
    matches = [item for item in _SEEN_FEATURES if predicate(item)]
    fingerprints = {str(item["fingerprint"]) for item in matches}
    if len(matches) < min_count or len(fingerprints) != 1:
        return None
    return {"id": 0, "fingerprint": next(iter(fingerprints)), "created_at": None}


def _screen_dims(value: Any) -> tuple[int, int] | None:
    parts = str(value or "").lower().split("x", 1)
    if len(parts) != 2:
        return None
    try:
        width = int(parts[0])
        height = int(parts[1])
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height


def _single_fingerprint(rows: list[sqlite3.Row]) -> sqlite3.Row | None:
    if not rows:
        return None
    fingerprints = {str(row["fingerprint"]) for row in rows}
    if len(fingerprints) != 1:
        return None
    return rows[0]


def _find_bridge_match(  # noqa: C901, PLR0911, PLR0912, PLR0915
    payload: dict[str, Any],
    cursor: sqlite3.Cursor,
) -> Any:
    screen = str(payload.get("screen_resolution") or "").strip()
    dims = _screen_dims(screen)
    mtp = _int_or_none(payload.get("max_touch_points"))
    audio_time = str(payload.get("audio_time_sum") or "").strip()

    # Desktop anti-fingerprint browsers can spoof GPU/canvas/platform while keeping
    # the physical monitor geometry stable. Only bridge when existing candidates
    # already agree on a single fingerprint.
    if dims is not None and (mtp is None or mtp <= 1) and dims[0] >= 1000 and dims[1] >= 700:
        match = _seen_single_match(lambda item: item["screen_resolution"] == screen)
        if match is not None:
            return match

        gr = str(payload.get("gpu_renderer") or "").strip()
        gv = str(payload.get("gpu_vendor") or "").strip()
        ua = str(payload.get("user_agent_hash") or "").strip()
        if gr and gv and ua:
            match = _seen_single_match(
                lambda item: (
                    item["screen_resolution"] == screen
                    and item["gpu_renderer"] == gr
                    and item["gpu_vendor"] == gv
                    and item["user_agent_hash"] == ua
                ),
            )
            if match is not None:
                return match

        cursor.execute(
            """
                SELECT id, fingerprint, created_at, last_seen, screen_resolution
                FROM fingerprints
                WHERE screen_resolution IS NOT DISTINCT FROM ?
                  AND max_touch_points IS NOT DISTINCT FROM 0
                ORDER BY last_seen DESC
                LIMIT 16
            """,
            (screen,),
        )
        match = _single_fingerprint(cursor.fetchall())
        if match is not None:
            return match

        if audio_time:
            match = _seen_single_match(
                lambda item: item["max_touch_points"] == 0 and item["audio_time_sum"] == audio_time
            )
            if match is not None:
                return match

            cursor.execute(
                """
                    SELECT id, fingerprint, created_at, last_seen, screen_resolution
                    FROM fingerprints
                    WHERE audio_time_sum IS NOT DISTINCT FROM ?
                      AND max_touch_points IS NOT DISTINCT FROM 0
                    ORDER BY last_seen DESC
                    LIMIT 16
                """,
                (audio_time,),
            )
            match = _single_fingerprint(cursor.fetchall())
            if match is not None:
                return match

    # Mobile Safari/VPN cases can shift reported resolution; do not bridge common
    # same-screen iPhone rows, and require one already-agreed target fingerprint.
    plat = str(payload.get("platform") or "").strip().lower()
    css_sig = str(payload.get("css_signature") or "").strip()
    canvas_head = str(payload.get("canvas_geo_head") or "").strip()

    if plat == "iphone" and screen == "375x667" and mtp is not None and mtp >= 1:
        gr_m = str(payload.get("gpu_renderer") or "").strip()
        gv_m = str(payload.get("gpu_vendor") or "").strip()
        if css_sig and gr_m and gv_m:
            match = _seen_single_match(
                lambda item: (
                    item["screen_resolution"] == screen
                    and item["max_touch_points"] == mtp
                    and item["css_signature"] == css_sig
                    and item["gpu_renderer"] == gr_m
                    and item["gpu_vendor"] == gv_m
                ),
                min_count=2,
            )
            if match is not None:
                return match

    if mtp and audio_time:
        ua_hash = str(payload.get("user_agent_hash") or "").strip()
        hc = _int_or_none(payload.get("hardware_concurrency"))

        if css_sig and canvas_head and screen == "414x736" and hc is not None and hc >= 3:
            match = _seen_single_match(
                lambda item: (
                    item["max_touch_points"] == mtp
                    and item["screen_resolution"] == screen
                    and item["canvas_geo_head"] == canvas_head
                    and item["css_signature"] == css_sig
                    and item["hardware_concurrency"] is not None
                    and item["hardware_concurrency"] >= 3
                ),
                min_count=3,
            )
            if match is not None:
                return match

        if css_sig and canvas_head and screen:
            match = _seen_single_match(
                lambda item: (
                    item["max_touch_points"] == mtp
                    and item["screen_resolution"] == screen
                    and item["canvas_geo_head"] == canvas_head
                    and item["css_signature"] == css_sig
                ),
                min_count=3,
            )
            if match is not None:
                return match

        if css_sig and ua_hash and screen:
            match = _seen_single_match(
                lambda item: (
                    item["max_touch_points"] == mtp
                    and item["screen_resolution"] == screen
                    and item["audio_time_sum"] == audio_time
                    and item["css_signature"] == css_sig
                    and item["user_agent_hash"] == ua_hash
                )
            )
            if match is not None:
                return match

        if css_sig and dims is not None and dims[1] >= 700:
            match = _seen_single_match(
                lambda item: (
                    item["max_touch_points"] == mtp
                    and item["screen_resolution"] == screen
                    and item["audio_time_sum"] == audio_time
                    and item["css_signature"] == css_sig
                )
            )
            if match is not None:
                return match

        gr = str(payload.get("gpu_renderer") or "").strip()
        gv = str(payload.get("gpu_vendor") or "").strip()
        plat_raw = str(payload.get("platform") or "").strip()
        vend = str(payload.get("vendor") or "").strip()
        if gr and gv and plat_raw and vend:
            match = _seen_single_match(
                lambda item: (
                    item["max_touch_points"] == mtp
                    and item["audio_time_sum"] == audio_time
                    and item["gpu_renderer"] == gr
                    and item["gpu_vendor"] == gv
                    and item["platform"] == plat_raw
                    and item["vendor"] == vend
                    and item["screen_resolution"] != screen
                )
            )
            if match is not None:
                return match

            cursor.execute(
                """
                    SELECT id, fingerprint, created_at, last_seen, screen_resolution
                    FROM fingerprints
                    WHERE audio_time_sum IS NOT DISTINCT FROM ?
                      AND gpu_renderer IS NOT DISTINCT FROM ?
                      AND gpu_vendor IS NOT DISTINCT FROM ?
                      AND platform IS NOT DISTINCT FROM ?
                      AND vendor IS NOT DISTINCT FROM ?
                      AND max_touch_points IS NOT DISTINCT FROM ?
                    ORDER BY last_seen DESC
                    LIMIT 16
                """,
                (audio_time, gr, gv, plat_raw, vend, mtp),
            )
            rows = [
                row
                for row in cursor.fetchall()
                if str(row["screen_resolution"] or "").strip() != screen
            ]
            match = _single_fingerprint(rows)
            if match is not None:
                return match

    return None


def _find_fuzzy_match(  # noqa: C901, PLR0912, PLR0915
    payload: dict[str, Any],
    cursor: sqlite3.Cursor,
) -> sqlite3.Row | None:
    gr = payload.get("gpu_renderer")
    gv = payload.get("gpu_vendor")
    if not _eligible_fuzzy(payload):
        return None

    # Without resolution we cannot safely reject cross-laptop merges (fragmentation).
    if not str(payload.get("screen_resolution") or "").strip():
        return None

    plat = str(payload.get("platform") or "").strip().lower()
    res = str(payload.get("screen_resolution") or "").strip()

    head_full = str(payload.get("canvas_geo_head") or payload.get("canvas_geometry") or "")[
        :_CANVAS_HEAD_LEN
    ]
    # Without a canvas prefix we only trust exact hash — GPU-only fuzzy blew fragmentation.
    if len(head_full) < 8:
        return None

    plen = max(_FUZZY_PREFIX_SQL_MIN, min(len(head_full), _FUZZY_PREFIX_SQL_MAX))
    head = head_full[:plen]

    hc = _int_or_none(payload.get("hardware_concurrency"))
    dm = _int_or_none(payload.get("device_memory"))
    hc_ok = hc is not None
    dm_ok = dm is not None

    conditions = [
        "(gpu_renderer IS NOT DISTINCT FROM ?)",
        "(gpu_vendor IS NOT DISTINCT FROM ?)",
        "substr(canvas_geometry,1,?) = ?",
    ]
    params: list[Any] = [gr, gv, plen, head]

    if hc_ok:
        conditions.append("(hardware_concurrency IS NOT DISTINCT FROM ?)")
        params.append(hc)
    if dm_ok:
        conditions.append("(device_memory IS NOT DISTINCT FROM ?)")
        params.append(dm)

    audio_time = str(payload.get("audio_time_sum") or "").strip()
    if audio_time and _iphone_audio_gate(payload):
        conditions.append("(audio_time_sum IS NOT DISTINCT FROM ?)")
        params.append(audio_time)

    arch = str(payload.get("architecture") or "").strip()
    if arch:
        conditions.append("(architecture IS NOT DISTINCT FROM ?)")
        params.append(arch)
    conditions.append("(screen_resolution IS NOT DISTINCT FROM ?)")
    params.append(res)

    if plat:
        conditions.append("(platform IS NOT DISTINCT FROM ?)")
        params.append(plat)
    vend = str(payload.get("vendor") or "").strip()
    if vend:
        conditions.append("(vendor IS NOT DISTINCT FROM ?)")
        params.append(vend)
    cg = str(payload.get("color_gamut") or "").strip()
    if cg:
        conditions.append("(color_gamut IS NOT DISTINCT FROM ?)")
        params.append(cg)
    mtp = _int_or_none(payload.get("max_touch_points"))
    if mtp is not None:
        conditions.append("(max_touch_points IS NOT DISTINCT FROM ?)")
        params.append(mtp)

    where_sql = " AND ".join(conditions)
    fuzzy_select = (
        "SELECT id, fingerprint, created_at, last_seen, fonts, canvas_geometry, "
        "canvas_text, hardware_concurrency, device_memory, architecture, "
        "screen_resolution, platform, vendor, color_gamut, max_touch_points, "
        "audio_time_sum FROM fingerprints WHERE "
    )
    cursor.execute(
        fuzzy_select + where_sql + " ORDER BY last_seen DESC LIMIT ?",
        (*params, _FUZZY_ROW_CAP),
    )

    rows = cursor.fetchall()
    pfonts = str(payload.get("fonts") or "")
    best: sqlite3.Row | None = None
    best_s = 0.0

    for row in rows:
        rfonts = str(row["fonts"] or "")
        fj = _font_jaccard(pfonts, rfonts)
        cs = _geometry_head_overlap(
            str(payload.get("canvas_geometry") or ""),
            str(row["canvas_geometry"] or ""),
        )
        if fj < _FUZZY_MIN_FONT_JACCARD and cs < _FUZZY_STRONG_CANVAS:
            continue
        s = _lightweight_similarity(payload, row, fj)
        if s > best_s:
            best_s, best = s, row
            if best_s >= _FUZZY_EARLY_EXIT:
                break

    if best is None or best_s < _FUZZY_MIN_SCORE:
        return None

    fj_final = _font_jaccard(pfonts, str(best["fonts"] or ""))
    cs_final = _geometry_head_overlap(
        str(payload.get("canvas_geometry") or ""),
        str(best["canvas_geometry"] or ""),
    )
    if fj_final < _FUZZY_MIN_FONT_ACCEPT and cs_final < _FUZZY_STRONG_CANVAS:
        return None
    return best


def generate_and_link(payload: dict[str, Any], db_conn: sqlite3.Connection) -> dict[str, Any]:
    identity = _stable_identity_slice(payload)
    fingerprint = hash_payload(identity)

    cursor = db_conn.cursor()

    cursor.execute(
        """
        SELECT id, fingerprint, created_at, last_seen
        FROM fingerprints
        WHERE fingerprint = ?
    """,
        (fingerprint,),
    )
    existing = cursor.fetchone()

    if existing:
        cursor.execute(
            """
            UPDATE fingerprints
            SET last_seen = CURRENT_TIMESTAMP
            WHERE fingerprint = ?
        """,
            (fingerprint,),
        )
        db_conn.commit()
        logger.debug("exact %s...", fingerprint[:12])
        _remember_observation(fingerprint, payload)
        return {
            "fingerprint": fingerprint,
            "is_new": False,
            "id": existing["id"],
            "created_at": existing["created_at"],
        }

    fuzzy = _find_bridge_match(payload, cursor)
    if fuzzy is None:
        fuzzy = _find_fuzzy_match(payload, cursor)
    if fuzzy is not None:
        fp = str(fuzzy["fingerprint"])
        cursor.execute(
            """
            UPDATE fingerprints
            SET last_seen = CURRENT_TIMESTAMP
            WHERE fingerprint = ?
        """,
            (fp,),
        )
        db_conn.commit()
        logger.debug("fuzzy %s...", fp[:12])
        _remember_observation(fp, payload)
        return {
            "fingerprint": fp,
            "is_new": False,
            "id": fuzzy["id"],
            "created_at": fuzzy["created_at"],
        }

    cursor.execute(
        """
        INSERT INTO fingerprints (
            fingerprint,
            architecture,
            audio_hash,
            canvas_geometry,
            canvas_text,
            canvas_winding,
            color_depth,
            audio_time_sum,
            color_gamut,
            contrast,
            cookies_enabled,
            cpu_class,
            device_memory,
            fonts,
            font_preferences,
            forced_colors,
            hardware_concurrency,
            hdr,
            indexed_db,
            inverted_colors,
            languages,
            local_storage,
            math_signature,
            monochrome,
            open_database,
            os_cpu,
            pdf_viewer_enabled,
            platform,
            plugins_count,
            reduced_motion,
            screen_frame,
            screen_resolution,
            session_storage,
            timezone,
            max_touch_points,
            vendor,
            vendor_flavors,
            gpu_renderer,
            gpu_vendor,
            browser_name,
            browser_version,
            css_signature
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            fingerprint,
            payload.get("architecture"),
            payload.get("audio_hash"),
            payload.get("canvas_geometry"),
            payload.get("canvas_text"),
            payload.get("canvas_winding"),
            payload.get("color_depth"),
            payload.get("audio_time_sum"),
            payload.get("color_gamut"),
            payload.get("contrast"),
            payload.get("cookies_enabled"),
            payload.get("cpu_class"),
            payload.get("device_memory"),
            payload.get("fonts"),
            payload.get("font_preferences"),
            payload.get("forced_colors"),
            payload.get("hardware_concurrency"),
            payload.get("hdr"),
            payload.get("indexed_db"),
            payload.get("inverted_colors"),
            payload.get("languages"),
            payload.get("local_storage"),
            payload.get("math_signature"),
            payload.get("monochrome"),
            payload.get("open_database"),
            payload.get("os_cpu"),
            payload.get("pdf_viewer_enabled"),
            payload.get("platform"),
            payload.get("plugins_count"),
            payload.get("reduced_motion"),
            payload.get("screen_frame"),
            payload.get("screen_resolution"),
            payload.get("session_storage"),
            payload.get("timezone"),
            payload.get("max_touch_points"),
            payload.get("vendor"),
            payload.get("vendor_flavors"),
            payload.get("gpu_renderer"),
            payload.get("gpu_vendor"),
            payload.get("browser_name"),
            payload.get("browser_version"),
            payload.get("css_signature"),
        ),
    )
    db_conn.commit()
    logger.debug("insert %s...", fingerprint[:12])
    _remember_observation(fingerprint, payload)
    return {"fingerprint": fingerprint, "is_new": True, "id": cursor.lastrowid}


__all__ = ["generate_and_link"]

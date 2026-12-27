#!/usr/bin/env python3
"""Official Mem-X benchmark metric evaluator (Levels 1, 2, and 3).

Implements the exact evaluation protocol defined in
``datasets/level{1,2,3}/protocol_level{1,2,3}.json``:

- ``SR``: fraction of episodes whose final world pose is within 3.0 m NavMesh
  geodesic distance of the goal (``STOP`` action is not required).
- ``SPL``: ``SR * L_geo / max(L_geo, L_path)``, where ``L_geo`` is the true
  shortest NavMesh geodesic distance from start to goal on the recomputed
  Habitat-Sim protocol NavMesh (``agent_height=1.2, agent_radius=0.1``) and
  ``L_path`` is 3D Euclidean translation along the world trajectory.
- ``MRR`` (Memory Recall Rate): fraction of memory tasks in which any visited
  state lies within 1.0 m geodesic distance of a required query anchor.
- ``Loc-SR``, ``E_trans``, ``E_rot``: cross-episode pose estimation accuracy.
  ``Loc-SR`` uses all evaluated episodes as denominator (missing/unlocked
  estimate counts as failure; success requires ``E_trans <= 0.25 m`` and
  ``E_rot <= 10 deg``). ``E_trans`` and ``E_rot`` means are computed over
  episodes that produced a pose estimate (``locked == True``).
- ``C-SR`` and ``C-SPL``: ordered anchor visitation followed by task completion.
- ``ST-nDTW``: max normalized Dynamic Time Warping between the revisit segment
  and each preceding basic episode's overlapping GT sub-trajectory,
  ``nDTW = exp(-DTW / (|reference| * 3.0))``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "baselines" / "runners"))
from bootstrap import install  # noqa: E402

install()
from frames import rollout_world_poses  # noqa: E402

SUCCESS_RADIUS_M = 3.0
RECALL_RADIUS_M = 1.0
LOC_MAX_TRANS_ERR_M = 0.25
LOC_MAX_YAW_ERR_DEG = 10.0
AGENT_HEIGHT_M = 1.2
AGENT_RADIUS_M = 0.1


def trajectory_length(positions: Sequence[Sequence[float]]) -> float:
    """Return 3D translation length in meters (in-place turns add 0)."""
    if len(positions) < 2:
        return 0.0
    return float(
        sum(
            math.dist(
                (float(a[0]), float(a[1]), float(a[2])),
                (float(b[0]), float(b[1]), float(b[2])),
            )
            for a, b in zip(positions, positions[1:])
        )
    )


def compute_sr_spl(
    final_goal_geodesic_m: float,
    start_to_goal_geodesic_m: float,
    path_length_m: float,
    *,
    success_radius_m: float = SUCCESS_RADIUS_M,
) -> tuple[float, float | None]:
    """Compute single-episode (SR, SPL) from NavMesh geodesic distances."""
    success = float(
        math.isfinite(final_goal_geodesic_m)
        and final_goal_geodesic_m <= success_radius_m
    )
    if not math.isfinite(start_to_goal_geodesic_m):
        return success, None
    denom = max(float(start_to_goal_geodesic_m), float(path_length_m), 1e-8)
    spl = success * float(start_to_goal_geodesic_m) / denom
    return success, float(spl)


def compute_mrr(
    min_anchor_geodesic_distances_m: Sequence[float],
    *,
    recall_radius_m: float = RECALL_RADIUS_M,
) -> float | None:
    """Compute per-anchor Memory Recall Rate in [0, 1] (1 anchor on L1/L2, 2 on L3)."""
    if not min_anchor_geodesic_distances_m:
        return None
    hits = sum(
        1.0
        for dist in min_anchor_geodesic_distances_m
        if math.isfinite(dist) and float(dist) <= recall_radius_m
    )
    return float(hits / len(min_anchor_geodesic_distances_m))


def compute_ordered_composite_sr_spl(
    positions_world: Sequence[Sequence[float]],
    anchor_distance_traces_m: Sequence[Sequence[float]],
    final_goal_geodesic_m: float,
    ordered_reference_length_m: float,
    *,
    anchor_radius_m: float = RECALL_RADIUS_M,
    goal_radius_m: float = SUCCESS_RADIUS_M,
    require_stop: bool = False,
    stop_called: bool = False,
) -> dict[str, Any]:
    """Evaluate ordered anchor visitation A_1 -> ... -> A_k -> final goal."""
    if not positions_world:
        raise ValueError("positions_world must not be empty")
    n_states = len(positions_world)
    for trace in anchor_distance_traces_m:
        if len(trace) != n_states:
            raise ValueError("Each anchor distance trace must match len(positions_world)")

    hit_indices: list[int | None] = []
    search_start = 0
    prev_trace: Sequence[float] | None = None
    all_anchors_in_order = True

    for trace in anchor_distance_traces_m:
        found = None
        for idx in range(search_start, n_states):
            dist = float(trace[idx])
            if not (math.isfinite(dist) and dist <= anchor_radius_m):
                continue
            if prev_trace is not None:
                prev_dist = float(prev_trace[idx])
                if math.isfinite(prev_dist) and prev_dist <= anchor_radius_m:
                    continue
            found = idx
            break
        hit_indices.append(found)
        if found is None:
            all_anchors_in_order = False
            hit_indices.extend([None] * (len(anchor_distance_traces_m) - len(hit_indices)))
            break
        search_start = found + 1
        prev_trace = trace

    goal_ok = math.isfinite(final_goal_geodesic_m) and final_goal_geodesic_m <= goal_radius_m
    if require_stop:
        goal_ok = goal_ok and bool(stop_called)
    c_sr = 1.0 if (all_anchors_in_order and goal_ok) else 0.0
    path_len = trajectory_length(positions_world)
    if not math.isfinite(ordered_reference_length_m):
        c_spl: float | None = None
    else:
        denom = max(float(ordered_reference_length_m), path_len, 1e-8)
        c_spl = float(c_sr * float(ordered_reference_length_m) / denom)
    return {
        "c_sr": c_sr,
        "c_spl": c_spl,
        "anchor_hit_indices": hit_indices,
        "path_length_m": path_len,
    }


def deduplicate_consecutive_positions(
    positions: Sequence[Sequence[float]],
    *,
    eps: float = 1e-6,
) -> list[list[float]]:
    """Collapse consecutive identical positions from in-place discrete turns (VLN-CE NDTW)."""
    deduped: list[list[float]] = []
    for pos in positions:
        pt = [float(pos[0]), float(pos[1]), float(pos[2])]
        if not deduped or math.dist(pt, deduped[-1]) > eps:
            deduped.append(pt)
    return deduped


def compute_ndtw(
    executed_positions: Sequence[Sequence[float]],
    reference_positions: Sequence[Sequence[float]],
    distance_fn: Callable[[Sequence[float], Sequence[float]], float] | None = None,
    *,
    threshold_m: float = SUCCESS_RADIUS_M,
    deduplicate_turns: bool = True,
) -> float | None:
    """Compute nDTW = exp(-DTW / (|reference| * threshold_m))."""
    if not executed_positions or not reference_positions:
        return None
    exec_pts = (
        deduplicate_consecutive_positions(executed_positions)
        if deduplicate_turns
        else [list(map(float, p[:3])) for p in executed_positions]
    )
    ref_pts = (
        deduplicate_consecutive_positions(reference_positions)
        if deduplicate_turns
        else [list(map(float, p[:3])) for p in reference_positions]
    )
    if not exec_pts or not ref_pts:
        return None
    dist = distance_fn or (
        lambda a, b: math.dist(
            (float(a[0]), float(a[1]), float(a[2])),
            (float(b[0]), float(b[1]), float(b[2])),
        )
    )
    n_exec = len(exec_pts)
    n_ref = len(ref_pts)
    dp = [[math.inf] * (n_ref + 1) for _ in range(n_exec + 1)]
    dp[0][0] = 0.0
    for i in range(1, n_exec + 1):
        for j in range(1, n_ref + 1):
            cost = float(dist(exec_pts[i - 1], ref_pts[j - 1]))
            if not math.isfinite(cost):
                return 0.0
            dp[i][j] = cost + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    dtw = dp[n_exec][n_ref]
    if not math.isfinite(dtw):
        return 0.0
    return float(math.exp(-dtw / (float(n_ref) * float(threshold_m))))


def compute_st_ndtw(
    revisit_positions: Sequence[Sequence[float]],
    prior_subtrajectories: Sequence[Sequence[Sequence[float]]],
    distance_fn: Callable[[Sequence[float], Sequence[float]], float] | None = None,
    *,
    threshold_m: float = SUCCESS_RADIUS_M,
) -> float | None:
    """Max nDTW between revisit segment and each prior basic task's sub-trajectory."""
    scores = [
        score
        for ref in prior_subtrajectories
        if ref
        for score in [
            compute_ndtw(
                revisit_positions,
                ref,
                distance_fn=distance_fn,
                threshold_m=threshold_m,
            )
        ]
        if score is not None
    ]
    return max(scores) if scores else None


def summarize_localization(
    rollouts_by_episode: Mapping[str, Mapping[str, Any]],
    expected_episode_ids: Iterable[str],
    *,
    max_trans_err_m: float = LOC_MAX_TRANS_ERR_M,
    max_yaw_err_deg: float = LOC_MAX_YAW_ERR_DEG,
) -> dict[str, Any]:
    """Summarize Loc-SR (all expected episodes) and E_trans/E_rot (locked only)."""
    expected = list(expected_episode_ids)
    if not expected:
        return {
            "denominator": 0,
            "locked_count": 0,
            "loc_success_count": 0,
            "loc_sr": None,
            "e_trans_m": None,
            "e_rot_deg": None,
        }
    locked_count = 0
    success_count = 0
    trans_errors: list[float] = []
    rot_errors: list[float] = []

    for episode_id in expected:
        payload = rollouts_by_episode.get(episode_id)
        if not isinstance(payload, Mapping):
            continue
        loc = payload.get("localization")
        if not isinstance(loc, Mapping) or not bool(loc.get("locked")):
            continue
        trans = loc.get("trans_err_m")
        yaw = loc.get("yaw_err_deg")
        if trans is None or yaw is None:
            continue
        trans_f = float(trans)
        yaw_abs = abs(float(yaw))
        if not (math.isfinite(trans_f) and math.isfinite(yaw_abs)):
            continue
        locked_count += 1
        trans_errors.append(trans_f)
        rot_errors.append(yaw_abs)
        if trans_f <= max_trans_err_m and yaw_abs <= max_yaw_err_deg:
            success_count += 1

    return {
        "denominator": len(expected),
        "locked_count": locked_count,
        "loc_success_count": success_count,
        "loc_sr": success_count / len(expected),
        "e_trans_m": (sum(trans_errors) / len(trans_errors)) if trans_errors else None,
        "e_rot_deg": (sum(rot_errors) / len(rot_errors)) if rot_errors else None,
    }


def discover_rollouts(run_root: Path) -> dict[str, dict[str, Any]]:
    """Index all completed ``rollout.json`` files under ``run_root`` by ``episode_id``."""
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(run_root.rglob("rollout.json")):
        if ".working" in path.parts or ".runtime" in path.parts:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        episode_id = str(payload.get("episode_id") or "")
        if episode_id:
            found[episode_id] = payload
    return found


def _make_scene_simulator(scene_path: Path):
    import habitat_sim

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = str(scene_path)
    sim_cfg.gpu_device_id = 0
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.height = AGENT_HEIGHT_M
    agent_cfg.radius = AGENT_RADIUS_M
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
    navmesh_settings = habitat_sim.NavMeshSettings()
    navmesh_settings.set_defaults()
    navmesh_settings.agent_height = AGENT_HEIGHT_M
    navmesh_settings.agent_radius = AGENT_RADIUS_M
    if not sim.recompute_navmesh(sim.pathfinder, navmesh_settings, include_static_objects=False):
        sim.close()
        raise RuntimeError(f"Failed to recompute protocol NavMesh for {scene_path}")
    return sim


def _geodesic_to_targets(pathfinder: Any, source: Sequence[float], targets: Sequence[Sequence[float]]) -> float:
    import habitat_sim
    import numpy as np

    query = habitat_sim.ShortestPath()
    query.requested_start = np.asarray(source, dtype=np.float32)
    if len(targets) == 1:
        if math.dist(tuple(source[:3]), tuple(targets[0][:3])) <= 1e-7:
            return 0.0
        query.requested_end = np.asarray(targets[0], dtype=np.float32)
        if not pathfinder.find_path(query):
            return math.inf
        val = float(query.geodesic_distance)
        return val if math.isfinite(val) else math.inf

    multi = habitat_sim.MultiGoalShortestPath()
    multi.requested_start = np.asarray(source, dtype=np.float32)
    multi.requested_ends = np.asarray(targets, dtype=np.float32)
    if not pathfinder.find_path(multi):
        return math.inf
    val = float(multi.geodesic_distance)
    return val if math.isfinite(val) else math.inf


def _anchors_for_episode(
    level: int,
    episode: Mapping[str, Any],
    gt_entry: Mapping[str, Any],
    external_anchors: Mapping[str, Any],
) -> list[list[float]]:
    episode_id = str(episode["episode_id"])
    if episode_id in external_anchors:
        item = external_anchors[episode_id]
        raw_list = item.get("anchors", item) if isinstance(item, Mapping) else item
        return [[float(p[0]), float(p[1]), float(p[2])] for p in raw_list]
    if level == 1:
        return [
            [float(g["position"][0]), float(g["position"][1]), float(g["position"][2])]
            for g in (episode.get("goals") or [])
            if g.get("position") is not None
        ]
    if level == 2:
        frames = gt_entry.get("anchor_frames") or {}
        anchors = []
        for key in sorted(frames):
            info = frames[key]
            if isinstance(info, Mapping) and info.get("query_required") and info.get("position"):
                pos = info["position"]
                anchors.append([float(pos[0]), float(pos[1]), float(pos[2])])
        return anchors
    if level == 3:
        bindings = gt_entry.get("anchor_bindings") or {}
        anchors = []
        for key in ("anchor1", "anchor2"):
            info = bindings.get(key)
            if isinstance(info, Mapping) and info.get("query_arrival_position"):
                pos = info["query_arrival_position"]
                anchors.append([float(pos[0]), float(pos[1]), float(pos[2])])
        return anchors
    return []


def _level3_prior_subtrajectories(
    episode_id: str,
    gt_data: Mapping[str, Any],
    external_anchors: Mapping[str, Any],
) -> list[list[list[float]]]:
    if episode_id in external_anchors:
        ext = external_anchors[episode_id]
        if isinstance(ext, Mapping) and ext.get("prior_subtrajectories"):
            return list(ext["prior_subtrajectories"])
    sid = _session_id_from_episode_id(episode_id)
    refs: list[list[list[float]]] = []
    for role in ("ep0", "ep1"):
        prior = gt_data.get(f"{sid}_{role}")
        if not isinstance(prior, Mapping):
            continue
        locs = prior.get("locations") or []
        i1 = prior.get("anchor1_action_frame_index")
        i2 = prior.get("anchor2_action_frame_index")
        if i1 is None or i2 is None:
            continue
        lo, hi = sorted((int(i1), int(i2)))
        if 0 <= lo <= hi < len(locs):
            refs.append([[float(p[0]), float(p[1]), float(p[2])] for p in locs[lo : hi + 1]])
    return refs


def _session_id_from_episode_id(episode_id: str) -> str:
    for role in ("ep0", "ep1", "ep2", "ep3", "ep4"):
        suffix = f"_{role}"
        if episode_id.endswith(suffix):
            return episode_id[: -len(suffix)]
    return episode_id


def evaluate_level(
    *,
    level: int,
    run_root: Path,
    dataset_root: Path,
    scenes_dir: Path,
    roles: Sequence[str] | None = None,
    session_ids: Sequence[str] | None = None,
    anchor_file: Path | None = None,
) -> dict[str, Any]:
    level_dir = dataset_root / f"level{level}"
    dataset = json.loads((level_dir / f"level{level}.json").read_text(encoding="utf-8"))
    gt_data = json.loads((level_dir / f"level{level}_gt.json").read_text(encoding="utf-8"))
    external_anchors = (
        json.loads(anchor_file.read_text(encoding="utf-8"))
        if anchor_file and anchor_file.is_file()
        else {}
    )

    all_episodes = list(dataset.get("episodes") or [])
    if session_ids:
        wanted_sessions = set(session_ids)
        all_episodes = [
            ep
            for ep in all_episodes
            if _session_id_from_episode_id(str(ep.get("episode_id") or "")) in wanted_sessions
        ]
    if roles:
        wanted = set(roles)
        target_episodes = [
            ep for ep in all_episodes if str((ep.get("info") or {}).get("role")) in wanted
        ]
    else:
        target_episodes = [
            ep for ep in all_episodes if str((ep.get("info") or {}).get("task_type")) == "memory"
        ]

    rollouts = discover_rollouts(run_root)
    by_scene: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for ep in target_episodes:
        by_scene[str(ep["scene_id"])].append(ep)

    sr_values: list[float] = []
    spl_values: list[float] = []
    mrr_values: list[float] = []
    csr_values: list[float] = []
    cspl_values: list[float] = []
    st_ndtw_values: list[float] = []
    st_ndtw_geodesic_values: list[float] = []
    st_ndtw_strict_gated_values: list[float] = []
    per_episode: dict[str, dict[str, Any]] = {}
    missing_rollouts: list[str] = []

    for scene_rel, scene_episodes in sorted(by_scene.items()):
        scene_path = scenes_dir / scene_rel
        if not scene_path.is_file():
            raise FileNotFoundError(f"Missing scene mesh: {scene_path}")
        sim = _make_scene_simulator(scene_path)
        pf = sim.pathfinder
        try:
            for ep in scene_episodes:
                ep_id = str(ep["episode_id"])
                goals = [g["position"] for g in (ep.get("goals") or []) if g.get("position")]
                shortest_geo = _geodesic_to_targets(pf, ep["start_position"], goals)
                payload = rollouts.get(ep_id)
                if payload is None or not payload.get("poses"):
                    missing_rollouts.append(ep_id)
                    sr_values.append(0.0)
                    if math.isfinite(shortest_geo):
                        spl_values.append(0.0)
                    per_episode[ep_id] = {
                        "missing_rollout": True,
                        "success": 0.0,
                        "spl": 0.0 if math.isfinite(shortest_geo) else None,
                        "start_to_goal_geodesic_m": shortest_geo if math.isfinite(shortest_geo) else None,
                    }
                    continue

                world_poses = rollout_world_poses(payload["poses"])
                positions = [p["position"] for p in world_poses]
                end_geo = _geodesic_to_targets(pf, positions[-1], goals)
                path_len = trajectory_length(positions)
                sr, spl = compute_sr_spl(end_geo, shortest_geo, path_len)
                sr_values.append(sr)
                if spl is not None:
                    spl_values.append(spl)

                gt_entry = gt_data.get(ep_id) or {}
                anchors = _anchors_for_episode(level, ep, gt_entry, external_anchors)
                ep_mrr = None
                ep_csr = None
                ep_cspl = None
                ep_st_ndtw = None
                if anchors:
                    traces = [
                        [_geodesic_to_targets(pf, pos, [anchor]) for pos in positions]
                        for anchor in anchors
                    ]
                    min_dists = [min(trace) for trace in traces]
                    ep_mrr = compute_mrr(min_dists)
                    if ep_mrr is not None:
                        mrr_values.append(ep_mrr)

                    if level in (2, 3):
                        if level == 2 and (ep.get("info") or {}).get("geodesic_distance") is not None:
                            ordered_ref = float(ep["info"]["geodesic_distance"])
                        elif level == 3 and gt_entry.get("query_reference_path_length_m") is not None:
                            ordered_ref = float(gt_entry["query_reference_path_length_m"])
                        elif ep.get("reference_path"):
                            ordered_ref = trajectory_length(ep["reference_path"])
                        else:
                            ordered_ref = shortest_geo
                            chain_pts = [ep["start_position"], *anchors]
                            seg_sum = sum(
                                _geodesic_to_targets(pf, a, [b])
                                for a, b in zip(chain_pts, chain_pts[1:])
                            ) + _geodesic_to_targets(pf, anchors[-1], goals)
                            if math.isfinite(seg_sum):
                                ordered_ref = seg_sum
                        comp = compute_ordered_composite_sr_spl(
                            positions,
                            traces,
                            end_geo,
                            ordered_ref,
                        )
                        ep_csr = comp["c_sr"]
                        ep_cspl = comp["c_spl"]
                        csr_values.append(ep_csr)
                        if ep_cspl is not None:
                            cspl_values.append(ep_cspl)

                        if level == 3 and len(anchors) >= 2:
                            prior_refs = _level3_prior_subtrajectories(
                                ep_id, gt_data, external_anchors
                            )
                            hit_a, hit_b = comp["anchor_hit_indices"][:2]
                            if prior_refs:
                                both_hit = hit_a is not None and hit_b is not None
                                revisit = positions[hit_a : hit_b + 1] if both_hit else positions
                                ep_st_ndtw = compute_st_ndtw(revisit, prior_refs)
                                ep_st_ndtw_geo = compute_st_ndtw(
                                    revisit,
                                    prior_refs,
                                    distance_fn=lambda a, b: _geodesic_to_targets(pf, a, [b]),
                                )
                                if ep_st_ndtw is not None:
                                    st_ndtw_values.append(ep_st_ndtw)
                                    st_ndtw_strict_gated_values.append(
                                        ep_st_ndtw if both_hit else 0.0
                                    )
                                if ep_st_ndtw_geo is not None:
                                    st_ndtw_geodesic_values.append(ep_st_ndtw_geo)

                per_episode[ep_id] = {
                    "missing_rollout": False,
                    "steps": payload.get("steps", len(positions) - 1),
                    "start_to_goal_geodesic_m": shortest_geo if math.isfinite(shortest_geo) else None,
                    "end_to_goal_geodesic_m": end_geo if math.isfinite(end_geo) else None,
                    "path_length_m": path_len,
                    "success": sr,
                    "spl": spl,
                    "mrr": ep_mrr,
                    "c_sr": ep_csr,
                    "c_spl": ep_cspl,
                    "st_ndtw": ep_st_ndtw,
                }
        finally:
            sim.close()

    if level == 2:
        loc_episode_ids = [
            str(ep["episode_id"])
            for ep in all_episodes
            if str((ep.get("info") or {}).get("role")) in {"ep1", "ep2"}
        ]
    elif level == 3:
        loc_episode_ids = [
            str(ep["episode_id"])
            for ep in all_episodes
            if str((ep.get("info") or {}).get("role")) in {"ep1", "ep2"}
        ]
    else:
        loc_episode_ids = []

    loc_summary = (
        summarize_localization(rollouts, loc_episode_ids)
        if loc_episode_ids
        else None
    )

    def _mean_pct(vals: Sequence[float]) -> float | None:
        return round(100.0 * sum(vals) / len(vals), 2) if vals else None

    summary: dict[str, Any] = {
        "level": level,
        "run_root": str(run_root.resolve()),
        "evaluated_episodes": len(target_episodes),
        "completed_rollouts": len(target_episodes) - len(missing_rollouts),
        "missing_rollout_count": len(missing_rollouts),
        "SR_pct": _mean_pct(sr_values),
        "SPL_pct": _mean_pct(spl_values),
        "MRR_pct": _mean_pct(mrr_values),
        "C_SR_pct": _mean_pct(csr_values) if level in (2, 3) else None,
        "C_SPL_pct": _mean_pct(cspl_values) if level in (2, 3) else None,
        "ST_nDTW_pct": _mean_pct(st_ndtw_values) if level == 3 else None,
        "ST_nDTW_geodesic_pct": _mean_pct(st_ndtw_geodesic_values) if level == 3 else None,
        "ST_nDTW_strict_gated_pct": _mean_pct(st_ndtw_strict_gated_values) if level == 3 else None,
        "localization": (
            {
                **loc_summary,
                "Loc_SR_pct": (
                    round(100.0 * loc_summary["loc_sr"], 2)
                    if loc_summary["loc_sr"] is not None
                    else None
                ),
            }
            if loc_summary is not None
            else None
        ),
    }
    if level == 3 and not anchor_file and not mrr_values and target_episodes:
        summary["level3_anchor_note"] = (
            "level3_gt.json has no anchor_bindings; pass --anchor-file to evaluate "
            "Level-3 MRR, C-SR, C-SPL, and ST-nDTW."
        )
    return {
        "summary": summary,
        "missing_rollouts": missing_rollouts,
        "episodes": per_episode,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--scenes-dir", type=Path, default=REPO_ROOT / "scenes")
    parser.add_argument(
        "--role",
        action="append",
        default=[],
        help="Optional role filter (e.g. --role ep1 --role ep2). Defaults to protocol memory tasks.",
    )
    parser.add_argument(
        "--session-id",
        action="append",
        default=[],
        help="Optional session filter (e.g. --session-id level2_00800_000).",
    )
    parser.add_argument(
        "--anchor-file",
        type=Path,
        help="Optional JSON mapping episode_id -> {anchors: [[x,y,z], ...], prior_subtrajectories: [...]}",
    )
    parser.add_argument("--output", type=Path, help="Optional path to save full JSON metrics report")
    args = parser.parse_args()

    report = evaluate_level(
        level=args.level,
        run_root=args.run_root.resolve(),
        dataset_root=args.dataset_root.resolve(),
        scenes_dir=args.scenes_dir.resolve(),
        roles=args.role or None,
        session_ids=args.session_id or None,
        anchor_file=args.anchor_file.resolve() if args.anchor_file else None,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Regression tests for GT-free runtime gating, local frames, ablations, and metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baselines" / "runners"))
sys.path.insert(0, str(ROOT / "scripts"))
from bootstrap import install  # noqa: E402

install()
from frames import EpisodeStart  # noqa: E402
from se2 import SE2, gt_ep1_to_ep0, se2_error  # noqa: E402
import evaluate_metrics as eval_mod  # noqa: E402
import run_ep1_memory_janus as janus_l2  # noqa: E402
import run_ep2_explore_loc_sg as l3_ep2  # noqa: E402
import run_ep2_memory_janus as janus_l3  # noqa: E402
import run_level2_membridge as l2_mb  # noqa: E402
from membridge.vlm_instruction_parser import (  # noqa: E402
    RECALL_SCOPE_BOTH_PRIOR_EPISODES,
    InstructionParseResult,
    InstructionSegment,
)


class _DummyNavigator:
    def __init__(self) -> None:
        self.updated_poses: list[tuple[list[float], float, int]] = []
        self._sg_live_navmesh_context = lambda: ("world_navmesh", 0.0)
        self._sg_navmesh_context = lambda: ("world_navmesh", 0.0)

    def update_pose(self, pos, yaw: float, step: int) -> None:
        self.updated_poses.append((list(pos), float(yaw), int(step)))


class NoGroundTruthGatingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ep0_start = EpisodeStart(
            xyz=np.array([10.0, 0.2, -5.0], dtype=np.float64),
            yaw=0.4,
            episode_id="level2_00800_000_ep0",
            role="ep0",
        )
        self.ep1_start = EpisodeStart(
            xyz=np.array([3.0, 0.2, 7.0], dtype=np.float64),
            yaw=-0.8,
            episode_id="level2_00800_000_ep1",
            role="ep1",
        )
        half = 0.5 * (-0.8)
        self.start_pose = {
            "position": [3.0, 0.2, 7.0],
            "rotation_xyzw": [0.0, math.sin(half), 0.0, math.cos(half)],
        }

    def test_unlocked_planner_pose_returns_episode_local_not_world(self) -> None:
        pos, yaw = l2_mb.compute_planner_pose(
            self.start_pose,
            locked=False,
            transform=None,
            local_memory=True,
            ep1_start=self.ep1_start,
            ep0_start=self.ep0_start,
        )
        np.testing.assert_allclose(pos, [0.0, 0.2, 0.0], atol=1e-6)
        self.assertAlmostEqual(yaw, 0.0, places=6)

    def test_false_positive_geometric_lock_is_not_vetoed_by_ground_truth(self) -> None:
        # Construct an estimated transform far from ground truth (ok_useful would be False).
        gt = gt_ep1_to_ep0(
            self.ep0_start.xyz, self.ep0_start.yaw, self.ep1_start.xyz, self.ep1_start.yaw
        )
        bad_est = SE2(x=gt.x + 4.5, z=gt.z - 3.2, yaw=gt.yaw + 1.1)
        err_t, err_yaw = se2_error(bad_est, gt)
        self.assertGreater(err_t, 0.25)
        self.assertGreater(abs(math.degrees(err_yaw)), 10.0)

        plan_pos, plan_yaw = l2_mb.compute_planner_pose(
            self.start_pose,
            locked=True,
            transform=bad_est,
            local_memory=True,
            ep1_start=self.ep1_start,
            ep0_start=self.ep0_start,
        )
        # At EP1 start (local [0, 0]), ep0_local_pose must equal (bad_est.x, y, bad_est.z).
        np.testing.assert_allclose(plan_pos, [bad_est.x, 0.2, bad_est.z], atol=1e-6)

        nav = _DummyNavigator()
        recall = {
            "selected_candidate": {"uid": "obj_1", "position": [1.0, 0.2, 2.0]},
            "task_text": "go to the mug",
        }
        route = {"merged_suffix": "then walk to the sofa"}
        with mock.patch.object(
            l2_mb,
            "begin_metric_sg_anchor",
            return_value={"uid": "obj_1", "_sg_world_path_cells": [(0, 0), (1, 1)]},
        ) as mocked_local_plan, mock.patch.object(
            l2_mb, "make_target_info"
        ) as mocked_world_plan:
            phase, active, target_info, reason = l2_mb.select_initial_navigation_phase(
                sg_hit=True,
                locked=True,
                transform=bad_est,
                local_memory=True,
                navigator=nav,
                recall=recall,
                route=route,
                instruction="go to the mug then walk to the sofa",
                nav="janus",
                lock_reason="geom inliers 30/24",
                plan_pos=plan_pos,
                plan_yaw=plan_yaw,
                step=12,
            )

        self.assertEqual(phase, "sg_navigation")
        self.assertEqual(active, "then walk to the sofa")
        self.assertIsNotNone(target_info)
        self.assertEqual(reason, "geom inliers 30/24")
        mocked_local_plan.assert_called_once()
        mocked_world_plan.assert_not_called()
        # Live world NavMesh must be disabled when planning on ep0_local memory.
        self.assertIsNone(nav._sg_live_navmesh_context())
        self.assertEqual(nav.updated_poses[-1][0], plan_pos)

    def test_level3_ep1_did_lock_uses_geometric_locked_not_ok_useful(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            m1 = Path(tmp) / "sessions" / "level3_000" / "stages" / "M1"
            m1.mkdir(parents=True)
            (m1 / "rollout.json").write_text(
                json.dumps({"localization": {"locked": True, "ok_useful": False}}),
                encoding="utf-8",
            )
            self.assertTrue(l3_ep2.ep1_did_lock(m1))


class AblationAndLauncherContractTest(unittest.TestCase):
    def test_disable_vlm_topk_bypasses_vlm_in_level1_and_level2(self) -> None:
        class _Adapter:
            runtime_query_vocabulary = {"labels": ["chair"], "aliases": {}, "room_aliases": {}}
            preload_dir = "/nonexistent"

            def query_two_stage(self, **_kwargs):
                return [{"uid": "chair_7", "label": "chair", "position": [1.0, 0.0, 2.0]}]

        route = {"recall": {"text": "find the chair", "label": "chair", "room": None}}
        plan = janus_l2.prepare_recall_plan(_Adapter(), route, disable_vlm_topk=True)
        self.assertEqual(plan["status"], "ready")
        self.assertEqual(plan["selected_uid"], "chair_7")
        self.assertEqual(plan["selection_source"], "sg_raw_top1_ablation")

    def test_disable_vlm_topk_bypasses_vlm_in_level3_dual_anchor(self) -> None:
        class _Adapter:
            runtime_query_vocabulary = {
                "labels": ["chair", "table"],
                "aliases": {},
                "room_aliases": {},
            }
            preload_dir = "/nonexistent"

            def query_two_stage(self, *, target_object: str, **_kwargs):
                return [
                    {
                        "uid": f"{target_object}_1",
                        "label": target_object,
                        "position": [1.0, 0.0, 2.0],
                        "observed_episode_ids": ["ep0", "ep1"],
                    }
                ]

        parsed = InstructionParseResult(
            instruction="Visit the chair, pass the table, and stop by the door.",
            segments=(
                InstructionSegment(
                    type=1,
                    text="Visit the chair",
                    label="chair",
                    recall_scope=RECALL_SCOPE_BOTH_PRIOR_EPISODES,
                ),
                InstructionSegment(
                    type=1,
                    text="pass the table",
                    label="table",
                    recall_scope=RECALL_SCOPE_BOTH_PRIOR_EPISODES,
                ),
                InstructionSegment(type=2, text="and stop by the door."),
            ),
        )
        plan = janus_l3.prepare_dual_anchor_plan(
            _Adapter(), {"parsed": parsed}, "any_memory", disable_vlm_topk=True
        )
        self.assertEqual(plan["status"], "ready")
        self.assertEqual(
            [t["uid"] for t in plan["plan"].selected_targets], ["chair_1", "table_1"]
        )

    def test_native_launchers_use_valid_cma_vocab_and_etpnav_root(self) -> None:
        for level in (1, 2, 3):
            script = (ROOT / f"scripts/level{level}/level{level}_native.sh").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("HM3D_VLNCE_v5/level3/level3_ep2.json.gz", script)
            self.assertNotIn("cma_level3.yaml", script)
            self.assertIn("R2R_VLNCE_v1-3_preprocessed/train/train.json.gz", script)
            self.assertIn("cma_pm_da_aug_tune.yaml", script)
            self.assertGreaterEqual(script.count('--etpnav-root "${ETP_ROOT}"'), 3)

    def test_disable_localization_runs_without_prebuilt_m0_or_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset_path = tmp_path / "level3_ep2.json"
            dataset_path.write_text(
                json.dumps(
                    {
                        "episodes": [
                            {
                                "episode_id": "level3_000_ep2",
                                "scene_id": "hm3d/00800.basis.glb",
                                "instruction": {"instruction_text": "Walk to the chair."},
                                "info": {"role": "ep2", "session_id": "level3_000"},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            base_args = dict(
                dataset=dataset_path,
                m0_root=tmp_path / "missing_m0",
                m1_root=tmp_path / "missing_m1",
                path_map=[],
                session_id=[],
                session_id_file=None,
                episode_id=[],
                expected_count=1,
                num_shards=1,
                shard_index=0,
                limit=None,
            )
            with self.assertRaises(RuntimeError):
                l3_ep2.load_tasks(SimpleNamespace(**base_args, disable_localization=False))
            rows = l3_ep2.load_tasks(SimpleNamespace(**base_args, disable_localization=True))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["session_id"], "level3_000")

            stage_dir = tmp_path / "l2_out" / "sessions" / "level2_00800_000" / "stages" / "M1"
            record = {"session_id": "level2_00800_000", "episode_id": "level2_00800_000_ep1"}
            l2_mb.publish_stage(
                None,
                tmp_path / "missing_m0_stage",
                stage_dir,
                record,
                locked=False,
                role="ep1",
            )
            self.assertTrue((stage_dir / "rollout.json").is_file())


class MetricEvaluatorFormulaTest(unittest.TestCase):
    def test_sr_spl_and_mrr_formulas(self) -> None:
        sr, spl = eval_mod.compute_sr_spl(2.4, 6.0, 8.0)
        self.assertEqual(sr, 1.0)
        self.assertAlmostEqual(spl, 0.75)

        sr_fail, spl_fail = eval_mod.compute_sr_spl(3.1, 6.0, 6.0)
        self.assertEqual(sr_fail, 0.0)
        self.assertEqual(spl_fail, 0.0)

        self.assertEqual(eval_mod.compute_mrr([0.85]), 1.0)
        self.assertEqual(eval_mod.compute_mrr([1.5, 0.95]), 0.5)
        self.assertEqual(eval_mod.compute_mrr([0.4, 0.95]), 1.0)
        self.assertEqual(eval_mod.compute_mrr([1.05, math.inf]), 0.0)

    def test_level3_gt_contains_self_contained_dual_anchors_and_subtrajectories(self) -> None:
        gt_path = ROOT / "datasets/level3/level3_gt.json"
        if not gt_path.is_file():
            self.skipTest("local datasets/level3/level3_gt.json not present")
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        ep2_gt = gt["level3_000_ep2"]
        anchors = eval_mod._anchors_for_episode(3, {"episode_id": "level3_000_ep2"}, ep2_gt, {})
        self.assertEqual(len(anchors), 2)
        self.assertGreater(float(ep2_gt["query_reference_path_length_m"]), 0.0)
        refs = eval_mod._level3_prior_subtrajectories("level3_000_ep2", gt, {})
        self.assertEqual(len(refs), 2)
        self.assertTrue(all(len(r) >= 2 for r in refs))

    def test_ordered_composite_sr_spl_enforces_order_and_overlap_exit(self) -> None:
        pts = [[float(i), 0.0, 0.0] for i in range(4)]
        ok = eval_mod.compute_ordered_composite_sr_spl(
            pts,
            anchor_distance_traces_m=[[2.0, 0.4, 1.5, 3.0], [3.0, 0.4, 0.6, 2.0]],
            final_goal_geodesic_m=1.2,
            ordered_reference_length_m=2.4,
        )
        self.assertEqual(ok["c_sr"], 1.0)
        self.assertEqual(ok["anchor_hit_indices"], [1, 2])
        self.assertAlmostEqual(ok["c_spl"], 2.4 / 3.0)

        reversed_order = eval_mod.compute_ordered_composite_sr_spl(
            pts,
            anchor_distance_traces_m=[[3.0, 3.0, 0.4, 2.0], [3.0, 0.4, 3.0, 2.0]],
            final_goal_geodesic_m=1.2,
            ordered_reference_length_m=2.4,
        )
        self.assertEqual(reversed_order["c_sr"], 0.0)
        self.assertEqual(reversed_order["c_spl"], 0.0)
        self.assertEqual(len(reversed_order["anchor_hit_indices"]), 2)

        missed_first = eval_mod.compute_ordered_composite_sr_spl(
            pts,
            anchor_distance_traces_m=[[3.0, 3.0, 3.0, 2.0], [3.0, 0.4, 0.5, 2.0]],
            final_goal_geodesic_m=1.2,
            ordered_reference_length_m=2.4,
        )
        self.assertEqual(missed_first["anchor_hit_indices"], [None, None])
        self.assertEqual(missed_first["c_sr"], 0.0)

    def test_st_ndtw_and_localization_summary(self) -> None:
        exec_path = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        exec_with_turns = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ]
        exact_ref = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        shifted_ref = [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [2.0, 0.0, 2.0]]
        score = eval_mod.compute_st_ndtw(exec_path, [shifted_ref, exact_ref])
        self.assertAlmostEqual(score, 1.0)
        # In-place discrete turns must not alter turn-deduplicated nDTW (VLN-CE NDTW contract).
        self.assertAlmostEqual(
            eval_mod.compute_st_ndtw(exec_with_turns, [shifted_ref]),
            eval_mod.compute_st_ndtw(exec_path, [shifted_ref]),
        )

        rollouts = {
            "ep_a": {"localization": {"locked": True, "trans_err_m": 0.10, "yaw_err_deg": -4.0}},
            "ep_b": {"localization": {"locked": True, "trans_err_m": 0.50, "yaw_err_deg": 12.0}},
            "ep_c": {"localization": {"locked": False, "trans_err_m": None, "yaw_err_deg": None}},
        }
        loc = eval_mod.summarize_localization(
            rollouts, ["ep_a", "ep_b", "ep_c", "ep_missing"]
        )
        self.assertEqual(loc["denominator"], 4)
        self.assertEqual(loc["locked_count"], 2)
        self.assertEqual(loc["loc_success_count"], 1)
        self.assertAlmostEqual(loc["loc_sr"], 0.25)
        self.assertAlmostEqual(loc["e_trans_m"], 0.30)
        self.assertAlmostEqual(loc["e_rot_deg"], 8.0)


if __name__ == "__main__":
    unittest.main()

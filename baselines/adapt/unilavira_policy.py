"""Official Uni-LaViRA policy adapter with upstream GroundedSAM + Semantic_Mapping + FMMPlanner.

Preserves the exact perception and local-planning stack of upstream
``ZeroShotVlnEvaluatorMP``:
- ``GroundedSAM`` (``GroundingDINO_SwinT_OGC`` + ``RepViTSAM``) open-vocabulary floor/obstacle segmentation
- ``Semantic_Mapping`` 3D voxel splatting and dynamic 24m x 24m @ 5cm semantic map
- ``_process_map`` / ``collision_check_fmm`` traversability and collision updates
- ``get_world_xz_from_pixel`` + traversable step-back target projection
- ``FusionMapPolicy`` / ``FMMPlanner`` Fast-Marching short-term goal controller
- ``VLMReasoningAgent`` (LA + VA + TODO memory + Second-Chance Backtracking + STOP double-check)
"""
from __future__ import annotations

from collections import defaultdict, deque
import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import quaternion
from PIL import Image


MAX_STEPS_TO_TARGET = 15
MAP_RESOLUTION_CM = 5
MAP_SIZE_CM = 2400
TARGET_REACHED_CELLS = 75.0 / MAP_RESOLUTION_CM  # 0.75 m = 15 cells
MIN_DEPTH_M = 0.10
MAX_DEPTH_M = 5.00
HISTORY_INTERVAL = 2


class _SilentViz:
    def __init__(self, width: int = 960, height: int = 720) -> None:
        self.width = int(width)
        self.height = int(height)

    def __getattr__(self, name: str):
        def _noop(*args: Any, **kwargs: Any) -> None:
            del args, kwargs
            return None

        return _noop


def _action_id(text: Any) -> int:
    """Map a raw single-step LA/direction payload to a Habitat discrete action id."""
    if isinstance(text, Mapping):
        stop = text.get("stop_signal", text.get("stop", False))
        if stop is True or (isinstance(stop, str) and stop.lower() == "true"):
            return 0
        action = str(text.get("action", "")).strip().lower()
        if action == "stop":
            return 0
        if action == "backtrack":
            return 2
        text = text.get("direction", action)
    name = str(text or "").lower()
    if "stop" in name:
        return 0
    if "left" in name or "behind" in name:
        return 2
    if "right" in name:
        return 3
    return 1


def _normalize_depth_for_la(depth_m: np.ndarray) -> np.ndarray:
    """Convert metric depth [0.1m, 5.0m] -> normalized [0, 1] as expected by upstream Uni-LaViRA."""
    d = np.asarray(depth_m, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    if d.size == 0:
        return d.copy()
    finite = d[np.isfinite(d) & (d > 0.0)]
    if finite.size and float(finite.max()) <= 1.05:
        return d.copy()
    out = np.zeros_like(d, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0.01)
    out[valid] = np.clip((d[valid] - MIN_DEPTH_M) / (MAX_DEPTH_M - MIN_DEPTH_M), 0.0, 1.0)
    return out


def _turn_sequence_for_direction(direction: str) -> list[int]:
    """Queue 30-degree Habitat turns to align with a 90-degree panorama direction."""
    d = str(direction or "forward").strip().lower()
    if d == "left":
        return [2, 2, 2]
    if d == "right":
        return [3, 3, 3]
    if d == "behind":
        return [2, 2, 2, 2, 2, 2]
    return []


def _resolve_grounded_sam_paths(uni_root: Path) -> dict[str, str]:
    repo_root = Path(__file__).resolve().parents[2]
    models_dir = Path(os.environ.get("MODELS_DIR", str(repo_root / "models")))

    gdino_cfg_candidates = [
        repo_root / ".local/groundingdino-source/groundingdino/config/GroundingDINO_SwinT_OGC.py",
        uni_root / "data/grounded_sam/GroundingDINO_SwinT_OGC.py",
        models_dir / "GroundingDINO_SwinT_OGC.py",
    ]
    gdino_cfg = next((p for p in gdino_cfg_candidates if p.is_file()), gdino_cfg_candidates[0])

    gdino_ckpt_candidates = [
        models_dir / "groundingdino_swint_ogc.pth",
        uni_root / "data/grounded_sam/groundingdino_swint_ogc.pth",
    ]
    gdino_ckpt = next((p for p in gdino_ckpt_candidates if p.is_file()), gdino_ckpt_candidates[0])

    repvit_candidates = [
        models_dir / "repvit_sam.pt",
        uni_root / "data/grounded_sam/repvit_sam.pt",
    ]
    repvit_ckpt = next((p for p in repvit_candidates if p.is_file()), repvit_candidates[0])

    sam_candidates = [
        models_dir / "sam_vit_h_4b8939.pth",
        uni_root / "data/grounded_sam/sam_vit_h_4b8939.pth",
    ]
    sam_ckpt = next((p for p in sam_candidates if p.is_file()), sam_candidates[0])

    bert_candidates = [
        models_dir / "bert-base-uncased",
        uni_root / "data/grounded_sam/bert-base-uncased",
    ]
    bert_dir = next((p for p in bert_candidates if p.is_dir()), bert_candidates[0])
    if bert_dir.is_dir():
        os.environ.setdefault("BERT_LOCAL_PATH", str(bert_dir))

    return {
        "gdino_cfg": str(gdino_cfg),
        "gdino_ckpt": str(gdino_ckpt),
        "repvit_ckpt": str(repvit_ckpt),
        "sam_ckpt": str(sam_ckpt),
    }


def _build_lavira_config(
    uni_root: Path,
    *,
    width: int = 960,
    height: int = 720,
    hfov: float = 90.0,
    agent_height: float = 1.2,
    turn_angle: float = 30.0,
    torch_gpu_id: int = 0,
):
    from habitat.config.default import Config as CN

    paths = _resolve_grounded_sam_paths(uni_root)
    cfg = CN()
    cfg.TORCH_GPU_ID = int(torch_gpu_id)
    cfg.NUM_ENVIRONMENTS = 1
    cfg.RESULTS_DIR = "/tmp/unilavira_eval_results"
    cfg.TASK_TYPE = "VLN"

    cfg.TASK_CONFIG = CN()
    cfg.TASK_CONFIG.SIMULATOR = CN()
    cfg.TASK_CONFIG.SIMULATOR.TURN_ANGLE = float(turn_angle)
    cfg.TASK_CONFIG.SIMULATOR.AGENT_0 = CN()
    cfg.TASK_CONFIG.SIMULATOR.AGENT_0.HEIGHT = float(agent_height)
    cfg.TASK_CONFIG.SIMULATOR.RGB_SENSOR = CN()
    cfg.TASK_CONFIG.SIMULATOR.RGB_SENSOR.WIDTH = int(width)
    cfg.TASK_CONFIG.SIMULATOR.RGB_SENSOR.HEIGHT = int(height)
    cfg.TASK_CONFIG.SIMULATOR.RGB_SENSOR.HFOV = float(hfov)
    cfg.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR = CN()
    cfg.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.WIDTH = int(width)
    cfg.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.HEIGHT = int(height)
    cfg.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.HFOV = float(hfov)
    cfg.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.MIN_DEPTH = float(MIN_DEPTH_M)
    cfg.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.MAX_DEPTH = float(MAX_DEPTH_M)

    cfg.MAP = CN()
    cfg.MAP.GROUNDING_DINO_CONFIG_PATH = paths["gdino_cfg"]
    cfg.MAP.GROUNDING_DINO_CHECKPOINT_PATH = paths["gdino_ckpt"]
    cfg.MAP.SAM_CHECKPOINT_PATH = paths["sam_ckpt"]
    cfg.MAP.RepViTSAM_CHECKPOINT_PATH = paths["repvit_ckpt"]
    cfg.MAP.SAM_ENCODER_VERSION = "vit_h"
    cfg.MAP.REPVITSAM = 1
    cfg.MAP.BOX_THRESHOLD = 0.25
    cfg.MAP.TEXT_THRESHOLD = 0.25
    cfg.MAP.FRAME_WIDTH = 160
    cfg.MAP.FRAME_HEIGHT = 120
    cfg.MAP.MAP_RESOLUTION = MAP_RESOLUTION_CM
    cfg.MAP.MAP_SIZE_CM = MAP_SIZE_CM
    cfg.MAP.GLOBAL_DOWNSCALING = 2
    cfg.MAP.VISION_RANGE = 100
    cfg.MAP.DU_SCALE = 1
    cfg.MAP.CAT_PRED_THRESHOLD = 5.0
    cfg.MAP.EXP_PRED_THRESHOLD = 1.0
    cfg.MAP.MAP_PRED_THRESHOLD = 1.0
    cfg.MAP.MAX_SEM_CATEGORIES = 16
    cfg.MAP.CENTER_RESET_STEPS = 25
    cfg.MAP.MIN_Z = 2
    cfg.MAP.VISUALIZE = False
    cfg.MAP.PRINT_IMAGES = False
    cfg.MAP.DEVICE = int(torch_gpu_id)
    cfg.MAP.HFOV = float(hfov)
    cfg.MAP.AGENT_HEIGHT = float(agent_height)
    cfg.MAP.NUM_ENVIRONMENTS = 1
    cfg.MAP.RESULTS_DIR = cfg.RESULTS_DIR

    cfg.EVAL = CN()
    cfg.EVAL.USE_TODO_LIST = True
    cfg.EVAL.BACKTRACK_SECOND_CHANCE = True
    cfg.EVAL.USE_CONTINUOUS_HISTORY = True
    cfg.EVAL.HISTORY_INTERVAL = HISTORY_INTERVAL
    cfg.EVAL.MIN_CONSTRAINT_STEPS = 10
    cfg.EVAL.MAX_CONSTRAINT_STEPS = 25
    cfg.EVAL.SCORE_THRESHOLD = 0.5
    cfg.EVAL.VALUE_THRESHOLD = 0.30
    cfg.EVAL.DECISION_THRESHOLD = 0.4
    cfg.EVAL.FMM_WAYPOINT_THRESHOLD = 2.0
    cfg.EVAL.FMM_GOAL_THRESHOLD = 1.0
    cfg.EVAL.CHANGE_THRESHOLD = -0.03
    return cfg


class UniLaViRADiscretePolicy:
    """Upstream Uni-LaViRA (GroundedSAM + Semantic_Mapping + FMMPlanner + LA/VA) adapter."""

    discrete_actions = True
    nav_name = "unilavira"

    def __init__(self, args: Any) -> None:
        root = Path(
            getattr(
                args,
                "unilavira_root",
                str(Path(__file__).resolve().parents[1] / "models" / "Uni-LaViRA"),
            )
        ).resolve()
        self.uni_root = root
        while str(root) in sys.path:
            sys.path.remove(str(root))
        sys.path.insert(0, str(root))
        loaded = sys.modules.get("vlnce_baselines")
        loaded_file = str(getattr(loaded, "__file__", "") or "")
        if loaded is not None and str(root) not in loaded_file:
            for key in list(sys.modules):
                if key == "vlnce_baselines" or key.startswith("vlnce_baselines."):
                    del sys.modules[key]
        for ext_mod in ("pose_utils",):
            mod_file = root / "habitat_extensions" / f"{ext_mod}.py"
            full_name = f"habitat_extensions.{ext_mod}"
            if mod_file.is_file() and full_name not in sys.modules:
                spec = importlib.util.spec_from_file_location(full_name, mod_file)
                module = importlib.util.module_from_spec(spec)
                sys.modules[full_name] = module
                assert spec.loader is not None
                spec.loader.exec_module(module)

        import torch
        from torchvision import transforms
        from skimage.morphology import binary_closing, disk, remove_small_objects
        import habitat_extensions.pose_utils as pu
        from vlnce_baselines.agent import VLMReasoningAgent
        from vlnce_baselines.map.mapping import Semantic_Mapping
        from vlnce_baselines.map.semantic_prediction import GroundedSAM
        from vlnce_baselines.models.fmm_planner import FMMPlanner
        from vlnce_baselines.models.Policy import FusionMapPolicy
        from vlnce_baselines.utils.constant import base_classes, map_channels
        from vlnce_baselines.utils.data_utils import OrderedSet
        from vlnce_baselines.utils.depth_utils import get_world_xz_from_pixel
        from vlnce_baselines.utils.map_utils import (
            angle_and_direction,
            angle_to_vector,
            collision_check_fmm,
            get_nearest_nonzero_waypoint,
            process_navigable_classes,
        )

        self._torch = torch
        self._pu = pu
        self._FMMPlanner = FMMPlanner
        self._OrderedSet = OrderedSet
        self._base_classes = base_classes
        self._map_channels = map_channels
        self._get_world_xz_from_pixel = get_world_xz_from_pixel
        self._angle_and_direction = angle_and_direction
        self._angle_to_vector = angle_to_vector
        self._collision_check_fmm = collision_check_fmm
        self._get_nearest_nonzero_waypoint = get_nearest_nonzero_waypoint
        self._process_navigable_classes = process_navigable_classes
        self._binary_closing = binary_closing
        self._disk = disk
        self._remove_small_objects = remove_small_objects

        dev_str = str(getattr(args, "device", "cuda:0"))
        self.device = torch.device(dev_str if torch.cuda.is_available() else "cpu")
        gpu_idx = self.device.index if self.device.type == "cuda" and self.device.index is not None else 0
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)

        self.width = 960
        self.height = 720
        self.hfov = 90.0
        self.agent_height = 1.2
        self.turn_angle = float(getattr(args, "turn_angle", 30.0) or 30.0)
        self.config = _build_lavira_config(
            root,
            width=self.width,
            height=self.height,
            hfov=self.hfov,
            agent_height=self.agent_height,
            turn_angle=self.turn_angle,
            torch_gpu_id=gpu_idx,
        )
        self.map_args = self.config.MAP
        self.resolution = int(self.config.MAP.MAP_RESOLUTION)
        self.map_shape = (
            self.config.MAP.MAP_SIZE_CM // self.resolution,
            self.config.MAP.MAP_SIZE_CM // self.resolution,
        )
        self.trans = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize(
                    (self.map_args.FRAME_HEIGHT, self.map_args.FRAME_WIDTH),
                    interpolation=Image.NEAREST,
                ),
            ]
        )

        self.visualizer = _SilentViz(self.width, self.height)
        self.segment_module = GroundedSAM(
            self.config, self.device, height=float(self.height), width=float(self.width)
        )
        self.mapping_module = Semantic_Mapping(self.config.MAP).to(self.device)
        self.mapping_module.eval()
        self.fmm_policy = FusionMapPolicy(self.config, self.mapping_module.map_shape[0])
        self.fmm_policy.reset()

        self.agent = VLMReasoningAgent(
            self.visualizer,
            task_type="VLN",
            use_guideline=True,
            use_working_memory=False,
            allow_move_behind=False,
            debug_logging=False,
            use_todo_list=True,
            backtrack_second_chance=True,
        )
        self.actor_steps = 0
        self.current_step = 0
        self._instruction: str | None = None
        self.begin_episode([0.0, 0.0, 0.0], 0.0)

    def _clear_active_plan(self) -> None:
        self.action_queue.clear()
        self.target_map_xy = None
        self.target_set_step = None
        self.going_to_stop = False
        self.panorama_got = False
        self.navigate_or_not = False
        self.backtracking_only = False

    def begin_episode(self, position: Sequence[float], heading: float, state: Any = None) -> None:
        del position, heading, state
        self.actor_steps = 0
        self.current_step = 0
        self._instruction = None
        if hasattr(self.agent, "reset"):
            self.agent.reset()
        self.agent.guideline = ""
        self.agent.todo_verification_feedback = ""

        self.visited_targets: list[dict[str, Any]] = []
        self.history_images: list[dict[str, Any]] = []
        self.action_queue: deque[int] = deque()
        self.target_map_xy: tuple[int, int] | None = None
        self.target_set_step: int | None = None
        self.going_to_stop = False
        self.panorama_got = False
        self.navigate_or_not = False
        self.backtracking_only = False
        self.stop_feedback = ""
        self.consecutive_stop_failures = 0
        self._last_emitted_action: int | None = None
        self._map_initialized = False
        self.last_sim_location = None
        self.current_pose = None
        self.last_pose = None
        self.full_map = None

        if hasattr(self, "mapping_module") and self.mapping_module is not None:
            self.classes = copy.deepcopy(self._base_classes)
            self.detected_classes = self._OrderedSet()
            self.floor = np.zeros(self.map_shape)
            self.frontiers = np.zeros(self.map_shape)
            self.traversable = np.zeros(self.map_shape)
            self.collision_map = np.zeros(self.map_shape)
            self.fmm_policy.reset()
            self.mapping_module.reset()

    def reset_episode(self, position: Sequence[float], heading: float) -> None:
        self.begin_episode(position, heading)

    def save_graphmap(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "nav_model": self.nav_name,
                    "actor_steps": int(self.actor_steps),
                    "env_steps": int(self.current_step),
                    "waypoints": len(self.visited_targets),
                }
            )
            + "\n",
            encoding="utf-8",
        )

    def _get_camera_intrinsics(self) -> np.ndarray:
        """Exact camera intrinsics from ZS_Evaluator_mp._get_camera_intrinsics."""
        hfov = float(self.hfov)
        width = float(self.width)
        height = float(self.height)
        fx = width / (2.0 * np.tan(np.deg2rad(hfov / 2.0)))
        fy = fx
        cx = width / 2.0
        cy = height / 2.0
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _preprocess_depth(self, depth_norm_hw1: np.ndarray, min_depth: float, max_depth: float) -> np.ndarray:
        """Exact ZS_Evaluator_mp._preprocess_depth (returns depth in centimeters)."""
        depth = depth_norm_hw1[:, :, 0] * 1.0
        for i in range(depth.shape[1]):
            col_max = depth[:, i].max()
            depth[:, i][depth[:, i] == 0.0] = col_max
        mask2 = depth > 0.99
        depth[mask2] = 0.0
        mask1 = depth == 0.0
        depth[mask1] = 1.0
        return min_depth * 100.0 + depth * (max_depth - min_depth) * 100.0

    def _get_sem_pred(self, bgr: np.ndarray) -> np.ndarray:
        cls2 = list(self.classes)
        if getattr(self.agent, "stair", False):
            cls2 = ["stairs"]
        elif self.current_step <= 12 and "stairs" not in cls2:
            cls2.append("stairs")
        masks, labels, annotated_images, _ = self.segment_module.segment(bgr, classes=cls2)
        self.mapping_module.rgb_vis = annotated_images
        class_names = []
        for label in labels:
            cname = " ".join(label.split(" ")[:-1])
            class_names.append(cname)
            self.detected_classes.add(cname)
        if len(self.detected_classes) == 0:
            self.detected_classes.add("not_a_cat")
        if masks.shape[0] > 0:
            same_label_idxs = defaultdict(list)
            for idx, item in enumerate(class_names):
                same_label_idxs[item].append(idx)
            combined_mask = np.zeros((len(same_label_idxs), *masks.shape[1:]))
            for i, idxs in enumerate(same_label_idxs.values()):
                combined_mask[i] = np.sum(masks[idxs, ...], axis=0)
            out_idx = [self.detected_classes.index(lbl) for lbl in same_label_idxs.keys()]
            final_masks = np.zeros((len(self.detected_classes), *masks.shape[1:]))
            final_masks[out_idx, ...] = combined_mask
        else:
            final_masks = np.zeros((len(self.detected_classes), self.height, self.width))
        return final_masks.transpose(1, 2, 0)

    def _batch_obs_single(self, rgb: np.ndarray, depth_norm_hw: np.ndarray):
        bgr = rgb[:, :, ::-1].astype(np.uint8)
        depth_hw1 = depth_norm_hw[:, :, np.newaxis]
        sem_seg_pred = self._get_sem_pred(bgr)
        depth_cm = self._preprocess_depth(depth_hw1, MIN_DEPTH_M, MAX_DEPTH_M)
        ds = self.width // self.map_args.FRAME_WIDTH
        if ds != 1:
            bgr_small = np.asarray(self.trans(bgr))
            depth_small = depth_cm[ds // 2 :: ds, ds // 2 :: ds]
            sem_small = sem_seg_pred[ds // 2 :: ds, ds // 2 :: ds]
        else:
            bgr_small = bgr
            depth_small = depth_cm
            sem_small = sem_seg_pred
        depth_small = np.expand_dims(depth_small, axis=2)
        state = np.concatenate((bgr_small, depth_small, sem_small), axis=2).transpose(2, 0, 1)
        return self._torch.from_numpy(state[np.newaxis, ...]).to(
            self.device, dtype=self._torch.float64
        )

    def _process_map(self, full_map_single: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact ZS_Evaluator_mp._process_map."""
        navigable_index = self._process_navigable_classes(self.detected_classes)
        not_navigable_index = [i for i in range(len(self.detected_classes)) if i not in navigable_index]
        fmap = self._remove_small_objects(full_map_single.astype(bool), min_size=64)

        obstacles = fmap[0, ...].astype(bool)
        explored_area = fmap[1, ...].astype(bool)
        if not_navigable_index:
            objects = np.sum(fmap[self._map_channels :, ...][not_navigable_index], axis=0).astype(bool)
        else:
            objects = np.zeros(fmap.shape[-2:], dtype=bool)

        selem = self._disk(3)
        obstacles_closed = self._binary_closing(obstacles, footprint=selem)
        objects_closed = self._binary_closing(objects, footprint=selem)
        if navigable_index:
            navigable = np.logical_or.reduce(fmap[self._map_channels :, ...][navigable_index])
        else:
            navigable = np.zeros(fmap.shape[-2:], dtype=bool)
        navigable = np.logical_and(navigable, np.logical_not(objects))
        navigable_closed = self._binary_closing(navigable, footprint=selem)

        untraversable = np.logical_or(objects_closed, obstacles_closed)
        untraversable[navigable_closed == 1] = 0
        untraversable = self._remove_small_objects(untraversable, min_size=64)
        untraversable = self._binary_closing(untraversable, footprint=selem)
        traversable = np.logical_not(untraversable)

        free_mask = 1 - np.logical_or(obstacles, objects)
        free_mask = np.logical_or(free_mask, navigable)
        floor = explored_area * free_mask
        floor = self._remove_small_objects(floor, min_size=400).astype(bool)
        floor = self._binary_closing(floor, footprint=selem)
        traversable = np.logical_or(floor, traversable)

        explored_closed = self._binary_closing(explored_area, footprint=selem)
        contours, _ = cv2.findContours(
            explored_closed.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        image = np.zeros(fmap.shape[-2:], dtype=np.uint8)
        image = cv2.drawContours(image, contours, -1, (255, 255, 255), thickness=3)
        frontiers = np.logical_and(floor, image)
        frontiers = self._remove_small_objects(frontiers.astype(bool), min_size=64)
        return traversable, floor, frontiers.astype(np.uint8)

    def _fmm_get_action(self, waypoint_yx: np.ndarray) -> int:
        """Exact FusionMapPolicy._get_action without disk PNG write side-effects."""
        x, y, heading = self.current_pose
        x_cell = x * (100.0 / self.resolution)
        y_cell = y * (100.0 / self.resolution)
        position = np.array([y_cell, x_cell])
        heading_neg = -1.0 * float(heading)
        rot_mat = np.array([[0, -1], [1, 0]])
        trav = self.traversable.copy()
        trav[self.collision_map == 1] = 0
        planner = self._FMMPlanner(self.config, trav, visualize=False)
        if trav[int(waypoint_yx[0]), int(waypoint_yx[1])] == 0:
            goal = self._get_nearest_nonzero_waypoint(trav, waypoint_yx)
        else:
            goal = waypoint_yx
        planner.set_goal(goal)
        self.fmm_policy.fmm_dist = planner.fmm_dist
        stg_x, stg_y, stop = planner.get_short_term_goal(position, None)
        sub_waypoint = np.array([stg_x, stg_y])
        heading_vec = np.dot(rot_mat, self._angle_to_vector(heading_neg))
        waypoint_vec = sub_waypoint - position
        if stop and self.fmm_policy.fixed_destination is not None:
            return 0
        if stop and self.fmm_policy.fixed_destination is None:
            return 2
        _, action = self._angle_and_direction(heading_vec, waypoint_vec, self.turn_angle)
        return int(action)

    def _update_semantic_map_with_obs(
        self,
        env: Any,
        rgb: np.ndarray,
        depth_norm_hw: np.ndarray,
        *,
        rel_pose_override: Sequence[float] | None = None,
        step_index: int | None = None,
    ) -> None:
        torch = self._torch
        step_val = self.current_step if step_index is None else int(step_index)
        if not self._map_initialized:
            self.classes = copy.deepcopy(self._base_classes)
            self.last_sim_location = self._pu.get_sim_location(env.sim)
            self.mapping_module.init_map_and_pose(num_detected_classes=len(self.detected_classes))
            rel = [0.0, 0.0, 0.0]
            batch_obs = self._batch_obs_single(rgb, depth_norm_hw)
            poses_t = torch.tensor([rel], dtype=torch.float32, device=self.device)
            self.mapping_module(batch_obs, poses_t, 0)
            self.full_map, full_pose, _ = self.mapping_module.update_map(0, self.detected_classes, 0)
            self.mapping_module.one_step_full_map.fill_(0.0)
            self.mapping_module.one_step_local_map.fill_(0.0)
            self.traversable, self.floor, self.frontiers = self._process_map(self.full_map[0])
            self.current_pose = full_pose[0].copy()
            self.last_pose = self.current_pose.copy()
            self._map_initialized = True
            return

        if rel_pose_override is not None:
            rel = [float(rel_pose_override[0]), float(rel_pose_override[1]), float(rel_pose_override[2])]
        else:
            dx, dy, do, self.last_sim_location = self._pu.get_pose_change(
                env.sim, self.last_sim_location
            )
            rel = [float(dx), float(dy), float(do)]

        batch_obs = self._batch_obs_single(rgb, depth_norm_hw)
        poses_t = torch.tensor([rel], dtype=torch.float32, device=self.device)
        self.mapping_module(batch_obs, poses_t, step_val)
        self.full_map, full_pose, _ = self.mapping_module.update_map(
            step_val, self.detected_classes, 0
        )
        self.mapping_module.one_step_full_map.fill_(0.0)
        self.mapping_module.one_step_local_map.fill_(0.0)
        self.traversable, self.floor, self.frontiers = self._process_map(self.full_map[0])

        prev_pose = self.current_pose.copy() if self.current_pose is not None else None
        self.last_pose = prev_pose
        self.current_pose = full_pose[0].copy()
        if rel_pose_override is None and prev_pose is not None and self._last_emitted_action == 1:
            cmap = self._collision_check_fmm(
                prev_pose, self.current_pose, self.resolution, self.mapping_module.map_shape
            )
            self.collision_map = np.logical_or(self.collision_map, cmap)
        self.traversable[self.collision_map == 1] = 0

    def _views(self, env: Any) -> tuple[Image.Image, list[dict[str, Any]]]:
        """Render 4 cardinal views (0, 90, 180, 270 deg) without moving the agent."""
        state = env.sim.get_agent_state()
        views: list[dict[str, Any]] = []
        step_id = int(getattr(self, "actor_steps", 0))
        for angle in (0, 90, 180, 270):
            rotation = (
                quaternion.from_rotation_vector([0.0, float(np.deg2rad(angle)), 0.0])
                * state.rotation
            )
            obs = env.sim.get_observations_at(
                position=state.position,
                rotation=rotation,
                keep_agent_at_new_pose=False,
            )
            if obs is None:
                raise RuntimeError(f"Could not render Uni-LaViRA panorama at {angle} degrees")
            rgb = np.asarray(obs["rgb"], dtype=np.uint8)[..., :3].copy()
            depth_m = np.asarray(obs["depth"], dtype=np.float32).copy()
            if depth_m.ndim == 3:
                depth_m = depth_m[..., 0]
            if hasattr(self, "visualizer"):
                self.visualizer.height, self.visualizer.width = int(rgb.shape[0]), int(rgb.shape[1])
            views.append(
                {
                    "rgb": rgb,
                    "depth": _normalize_depth_for_la(depth_m),
                    "depth_m": depth_m,
                    "angle": angle,
                    "step": step_id,
                }
            )
        return Image.fromarray(views[0]["rgb"]).convert("RGB"), views

    def _collect_12view_panorama_and_update_map(
        self, env: Any
    ) -> tuple[Image.Image, list[dict[str, Any]]]:
        """Mirror ZS_Evaluator_mp.get_panorama: fuse all 12x30-deg views into Semantic_Mapping."""
        state = env.sim.get_agent_state()
        panorama_frames: list[dict[str, Any]] = []
        turn_rad = math.radians(30.0)
        for turn_step in range(1, 13):
            angle_deg = (turn_step * 30) % 360
            rotation = (
                quaternion.from_rotation_vector(
                    [0.0, float(np.deg2rad(turn_step * 30)), 0.0]
                )
                * state.rotation
            )
            obs = env.sim.get_observations_at(
                position=state.position,
                rotation=rotation,
                keep_agent_at_new_pose=False,
            )
            if obs is None:
                raise RuntimeError(f"Could not render Uni-LaViRA panorama at {angle_deg} degrees")
            rgb = np.asarray(obs["rgb"], dtype=np.uint8)[..., :3].copy()
            depth_m = np.asarray(obs["depth"], dtype=np.float32).copy()
            if depth_m.ndim == 3:
                depth_m = depth_m[..., 0]
            depth_norm = _normalize_depth_for_la(depth_m)
            panorama_frames.append(
                {
                    "rgb": rgb,
                    "depth": depth_norm,
                    "depth_m": depth_m,
                    "angle": angle_deg,
                    "step": turn_step,
                }
            )
            self._update_semantic_map_with_obs(
                env,
                rgb,
                depth_norm,
                rel_pose_override=(0.0, 0.0, turn_rad),
                step_index=self.current_step + turn_step,
            )
        panorama_frames = [panorama_frames[-1]] + panorama_frames[:-1]
        four_views = panorama_frames[::3]
        return Image.fromarray(four_views[0]["rgb"]).convert("RGB"), four_views

    def _project_bbox_to_map_xy(
        self,
        bbox: Mapping[str, Any],
        depth_norm_hw: np.ndarray,
        pose_for_proj: np.ndarray,
    ) -> tuple[int, int]:
        """Exact ZS_Evaluator_mp Step-2 pixel->world->map projection with traversable step-back."""
        depth_m_map = self._preprocess_depth(depth_norm_hw[:, :, np.newaxis], MIN_DEPTH_M, MAX_DEPTH_M) / 100.0
        stair = getattr(self.agent, "stair", False)
        if not stair or stair == "down":
            coords = (
                int((bbox.get("x1", 0) + bbox.get("x2", 0)) / 2.0),
                min(int(bbox.get("y2", 0)), self.height - 1),
            )
        else:
            coords = (
                int((bbox.get("x1", 0) + bbox.get("x2", 0)) / 2.0),
                max(0, int(bbox.get("y1", 0))),
            )

        intrinsics = self._get_camera_intrinsics()
        new_tx, new_ty = int(self.map_shape[0] // 2), int(self.map_shape[1] // 2)
        for _ in range(60):
            target = self._get_world_xz_from_pixel(
                pixel_coords=coords,
                depth_image=depth_m_map,
                full_pose=pose_for_proj,
                camera_intrinsics=intrinsics,
            )
            new_tx = max(0, min(int(target[0] * 100.0 / self.resolution), self.map_shape[0] - 1))
            new_ty = max(0, min(int(target[1] * 100.0 / self.resolution), self.map_shape[1] - 1))
            if self.traversable[new_ty, new_tx] == 1 or float(depth_m_map.max()) < 0.1:
                return new_tx, new_ty
            depth_m_map = depth_m_map - 0.1
        return new_tx, new_ty

    def _deduplicate_reached_waypoint(self) -> None:
        if len(self.visited_targets) < 2:
            return
        cur = self.visited_targets[-1].get("world_coords")
        if cur is None:
            return
        for prior in self.visited_targets[:-1]:
            pc = prior.get("world_coords")
            if pc is not None and math.hypot(cur[0] - pc[0], cur[1] - pc[1]) < TARGET_REACHED_CELLS:
                self.visited_targets.pop()
                return

    def observe_and_act(
        self,
        env: Any,
        instruction: str,
        position: Sequence[float],
        heading: float,
        *,
        act: bool,
    ) -> tuple[int | None, float | None, float | None]:
        del position, heading

        if self._instruction is not None and instruction != self._instruction:
            self._clear_active_plan()
        self._instruction = instruction

        raw_obs = env.sim.get_sensor_observations()
        cur_rgb = np.asarray(raw_obs["rgb"], dtype=np.uint8)[..., :3].copy()
        cur_depth_raw = np.asarray(raw_obs["depth"], dtype=np.float32).copy()
        if cur_depth_raw.ndim == 3:
            cur_depth_raw = cur_depth_raw[..., 0]
        cur_depth_norm = _normalize_depth_for_la(cur_depth_raw)

        if (cur_rgb.shape[1], cur_rgb.shape[0]) != (self.width, self.height):
            self.width, self.height = int(cur_rgb.shape[1]), int(cur_rgb.shape[0])
            self.visualizer.width, self.visualizer.height = self.width, self.height

        with self._torch.no_grad():
            self._update_semantic_map_with_obs(env, cur_rgb, cur_depth_norm)

        if self.current_step % HISTORY_INTERVAL == 0:
            self.history_images.append(
                {"step": int(self.current_step), "image": Image.fromarray(cur_rgb).convert("RGB")}
            )

        if not act:
            self.current_step += 1
            self._last_emitted_action = None
            return None, None, None

        def _emit(act_id: int) -> tuple[int, None, None]:
            self.current_step += 1
            self._last_emitted_action = int(act_id)
            return int(act_id), None, None

        if self.action_queue:
            return _emit(self.action_queue.popleft())

        agent_map_x = int(self.current_pose[0] * 100.0 / self.resolution)
        agent_map_y = int(self.current_pose[1] * 100.0 / self.resolution)

        # Step 4: Check waypoint arrival (<0.75m = 15 cells) or 15-step timeout.
        if self.target_map_xy is not None:
            tx, ty = self.target_map_xy
            dist_cells = math.hypot(tx - agent_map_x, ty - agent_map_y)
            steps_since = (
                self.current_step - self.target_set_step
                if self.target_set_step is not None
                else 0
            )
            if steps_since >= MAX_STEPS_TO_TARGET:
                if len(self.visited_targets) > 0 and not self.going_to_stop:
                    self.visited_targets.pop()
                self.target_map_xy = None
                self.target_set_step = None
                self.panorama_got = False
                self.navigate_or_not = False
                self.backtracking_only = False
            elif dist_cells < TARGET_REACHED_CELLS:
                self._deduplicate_reached_waypoint()
                self.target_map_xy = None
                self.target_set_step = None
                self.panorama_got = False
                self.navigate_or_not = False
                self.backtracking_only = False

        for _ in range(3):
            if self.action_queue:
                return _emit(self.action_queue.popleft())

            # Step 1A: Double-check STOP after approaching the VA-grounded target.
            if self.target_map_xy is None and not self.panorama_got and self.going_to_stop:
                with self._torch.no_grad():
                    _, views = self._collect_12view_panorama_and_update_map(env)
                self.actor_steps += 1
                should_stop, _ = self.agent.double_check_stop(
                    instruction,
                    views,
                    self.visited_targets,
                    episode_id="ep",
                    step=self.current_step,
                    history_images=self.history_images,
                )
                if should_stop:
                    self.consecutive_stop_failures = 0
                    print(
                        f"[unilavira] wp={len(self.visited_targets)} step={self.current_step} STOP confirmed",
                        flush=True,
                    )
                    return _emit(0)
                self.going_to_stop = False
                self.navigate_or_not = False
                self.panorama_got = False
                self.consecutive_stop_failures += 1
                self.stop_feedback = (
                    "System: Your previous decision to STOP was rejected by the double-check "
                    f"mechanism because the target was not clearly visible or not close enough "
                    f"(Failure count: {self.consecutive_stop_failures}). Please navigate closer "
                    "to the target or verify your position."
                )
                if self.consecutive_stop_failures >= 3:
                    self.stop_feedback = ""
                    self.consecutive_stop_failures = 0
                    print(
                        f"[unilavira] wp={len(self.visited_targets)} step={self.current_step} STOP forced after 3 checks",
                        flush=True,
                    )
                    return _emit(0)
                continue

            # Step 1B: Collect 12-view semantic panorama and query LA for direction or backtrack.
            if self.target_map_xy is None and not self.navigate_or_not:
                with self._torch.no_grad():
                    frame, views = self._collect_12view_panorama_and_update_map(env)
                agent_map_x = int(self.current_pose[0] * 100.0 / self.resolution)
                agent_map_y = int(self.current_pose[1] * 100.0 / self.resolution)
                self.visited_targets.append(
                    {
                        "step": int(self.current_step),
                        "init_image": frame,
                        "panorama_frames": views,
                        "world_coords": (agent_map_x, agent_map_y),
                        "full_pose": self.current_pose.copy(),
                    }
                )
                combined_feedback = self.stop_feedback
                todo_fb = getattr(self.agent, "todo_verification_feedback", "")
                if todo_fb:
                    combined_feedback = (combined_feedback + "\n" + todo_fb).strip()
                    self.agent.todo_verification_feedback = ""

                self.actor_steps += 1
                decision = self.agent.navigate_or_backtrack(
                    instruction=instruction,
                    visited_targets=self.visited_targets,
                    feedback=combined_feedback,
                    episode_id="ep",
                    step=self.current_step,
                    history_images=self.history_images,
                )
                act_kind = str(decision.get("action", "NAVIGATE")).upper()
                if act_kind in ("NAVIGATE", "BACKTRACK"):
                    self.stop_feedback = ""

                if act_kind == "BACKTRACK":
                    wp_id = decision.get("waypoint", 0)
                    if isinstance(wp_id, int) and 0 <= wp_id < len(self.visited_targets) - 1:
                        up_to = self.visited_targets[: wp_id + 1]
                        failed_path = self.visited_targets[wp_id + 1 :]
                        bt_pt = up_to[-1]
                        if getattr(self.agent, "backtrack_second_chance", True):
                            self.actor_steps += 1
                            new_dir, _ = self.agent.replan_at_backtrack(
                                instruction,
                                up_to,
                                failed_path,
                                episode_id="ep",
                                step=self.current_step,
                                history_images=self.history_images,
                            )
                            bt_views = bt_pt["panorama_frames"]
                            dir_map = {"forward": 0, "left": 90, "behind": 180, "right": 270}
                            f_idx = dir_map.get(new_dir, 0) // 90
                            if f_idx < len(bt_views):
                                dir_view = bt_views[f_idx]
                                self.actor_steps += 1
                                bbox = self.agent.query_llm(
                                    instruction=instruction,
                                    visited_targets=up_to,
                                    rgb_image=dir_view["rgb"],
                                    depth_image=dir_view["depth"],
                                    width=int(dir_view["rgb"].shape[1]),
                                    height=int(dir_view["rgb"].shape[0]),
                                    current_step=self.current_step,
                                    progress_analysis="Backtracking and Replanning",
                                    episode_id="ep",
                                )
                                base_pose = bt_pt.get("full_pose")
                                if base_pose is not None:
                                    view_pose = np.asarray(base_pose, dtype=np.float64).copy()
                                    view_pose[2] = (view_pose[2] + float(dir_view["angle"])) % 360.0
                                    self.target_map_xy = self._project_bbox_to_map_xy(
                                        bbox, dir_view["depth"], view_pose
                                    )
                                else:
                                    self.target_map_xy = tuple(map(int, bt_pt["world_coords"]))
                            else:
                                self.target_map_xy = tuple(map(int, bt_pt["world_coords"]))
                            revisit_wp = {
                                **bt_pt,
                                "step": int(self.current_step),
                                "is_revisit": True,
                                "original_waypoint_id": wp_id,
                                "direction_decision": new_dir,
                                "progress_analysis": "Backtracking Re-plan",
                            }
                            self.visited_targets.append(revisit_wp)
                            self.backtracking_only = False
                        else:
                            self.target_map_xy = tuple(map(int, bt_pt["world_coords"]))
                            self.backtracking_only = True
                        self.target_set_step = int(self.current_step)
                        self.panorama_got = False
                        self.navigate_or_not = True
                        continue
                    act_kind = "NAVIGATE"

                self.navigate_or_not = True
                self.panorama_got = True
                direction = str(decision.get("direction", "forward")).strip().lower()
                self.going_to_stop = bool(
                    decision.get("stop_signal", False) or act_kind == "STOP"
                )
                self.visited_targets[-1].update(
                    {
                        "progress_analysis": decision.get("progress_analysis", ""),
                        "reasoning": decision.get("reasoning", ""),
                        "direction_decision": direction,
                    }
                )
                dir_map = {"forward": 0, "left": 90, "behind": 180, "right": 270}
                f_idx = dir_map.get(direction, 0) // 90
                if f_idx < len(views):
                    self.visited_targets[-1]["dir_image"] = Image.fromarray(
                        views[f_idx]["rgb"]
                    ).convert("RGB")
                    self.visited_targets[-1]["turn_action"] = f"turn {direction}"

                turns = _turn_sequence_for_direction(direction)
                if turns:
                    self.action_queue.extend(turns)
                    return _emit(self.action_queue.popleft())

            # Step 2: Facing the chosen direction -> query VA for target bbox and project onto FMM map.
            if self.target_map_xy is None and self.panorama_got and not self.action_queue:
                progress_analysis = (
                    self.visited_targets[-1].get("progress_analysis", "")
                    if self.visited_targets
                    else ""
                )
                planned_action = "STOP" if self.going_to_stop else "NAVIGATE"
                self.actor_steps += 1
                bbox = self.agent.query_llm(
                    instruction=instruction,
                    visited_targets=self.visited_targets,
                    rgb_image=cur_rgb,
                    depth_image=cur_depth_norm,
                    width=int(cur_rgb.shape[1]),
                    height=int(cur_rgb.shape[0]),
                    current_step=self.current_step,
                    progress_analysis=progress_analysis,
                    planned_action=planned_action,
                    episode_id="ep",
                )
                if self.visited_targets:
                    self.visited_targets[-1].update(
                        {
                            "description": bbox.get("target", "unknown target"),
                            "bbox": bbox,
                            "llm_reasoning": bbox.get("reasoning", ""),
                            "llm_progress": bbox.get("progress", ""),
                        }
                    )
                self.target_map_xy = self._project_bbox_to_map_xy(
                    bbox, cur_depth_norm, self.current_pose
                )
                self.target_set_step = int(self.current_step)
                self.panorama_got = False
                print(
                    f"[unilavira-fmm] wp={len(self.visited_targets)} step={self.current_step} "
                    f"target_obj={bbox.get('target', '')!r} map_xy={self.target_map_xy} "
                    f"stop_intent={self.going_to_stop}",
                    flush=True,
                )

            # Step 3: Upstream FMMPlanner short-term goal action on GroundedSAM traversability map.
            if self.target_map_xy is not None:
                waypoint_yx = np.array([self.target_map_xy[1], self.target_map_xy[0]])
                nav_action = self._fmm_get_action(waypoint_yx)
                return _emit(nav_action)

        return _emit(1)

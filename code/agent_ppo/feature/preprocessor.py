#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Drone Delivery feature preprocessor.
"""


import numpy as np
from agent_ppo.conf.conf import Config


ACTION_DELTAS = [
    (1, 0),   # 0 right
    (1, -1),  # 1 right-up
    (0, -1),  # 2 up
    (-1, -1), # 3 left-up
    (-1, 0),  # 4 left
    (-1, 1),  # 5 left-down
    (0, 1),   # 6 down
    (1, 1),   # 7 right-down
]


def norm(v, max_v, min_v=0.0):
    """Normalize value to [0, 1] after clipping."""
    v = np.clip(v, min_v, max_v)
    return (v - min_v) / max(max_v - min_v, 1e-6)


def _l2_dist(p1, p2):
    return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))


def _safe_pos(entity, default=(0.0, 0.0)):
    pos = entity.get("pos", {}) if isinstance(entity, dict) else {}
    return (
        float(pos.get("x", default[0])),
        float(pos.get("z", default[1])),
    )


def _station_pos_feature(found, cur_pos, target_pos, is_target=False):
    relative_pos = (target_pos[0] - cur_pos[0], target_pos[1] - cur_pos[1])
    dist = _l2_dist(cur_pos, target_pos)
    abs_norm = norm(np.array(target_pos), Config.MAX_COORD, Config.MIN_COORD)
    return np.array(
        [
            float(found),
            norm(relative_pos[0] / max(dist, 1e-4), 1.0, -1.0),
            norm(relative_pos[1] / max(dist, 1e-4), 1.0, -1.0),
            abs_norm[0],
            abs_norm[1],
            norm(dist, Config.MAX_DIST),
            1.0 if is_target else 0.0,
        ],
        dtype=np.float32,
    )


class Preprocessor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.cur_pos = (0.0, 0.0)
        self.prev_pos = None
        self.has_prev_state = False

        self.step_no = 0
        self.max_step = 1000

        self.battery = 100.0
        self.battery_max = 100.0
        self.battery_ratio = 1.0
        self.prev_battery_ratio = 1.0

        self.packages = []
        self.prev_package_count = 0

        self.delivered = 0
        self.last_delivered = 0

        self.stations = []
        self.chargers = []
        self.warehouse = None
        self.npcs = []

        self.local_map = None
        self.env_legal_act = [1] * Config.ACTION_NUM
        self.legal_action = [1] * Config.ACTION_NUM

        self.last_action = -1
        self.last_move_blocked = 0.0

        self.target_visible = 0.0
        self.nav_target_pos = None
        self.nav_dist = None
        self.prev_nav_dist = None

        self.charger_dist = None
        self.prev_charger_dist = None

        self.min_npc_dist = 1e9

        self.visited_cells = set()

        self.charge_count = 0
        self.prev_charge_count = 0
        self.warehouse_count = 0
        self.prev_warehouse_count = 0

    def _parse_obs(self, env_obs):
        obs = env_obs.get("observation", {})
        frame_state = obs.get("frame_state", {})
        hero = frame_state.get("heroes", {})

        old_pos = self.cur_pos
        hero_pos = hero.get("pos", {})
        self.cur_pos = (
            float(hero_pos.get("x", old_pos[0])),
            float(hero_pos.get("z", old_pos[1])),
        )
        self.prev_pos = old_pos

        self.last_move_blocked = 0.0
        if self.has_prev_state and self.last_action >= 0 and self.cur_pos == old_pos:
            self.last_move_blocked = 1.0
        self.has_prev_state = True

        self.battery = float(hero.get("battery", self.battery_max))
        self.battery_max = max(float(hero.get("battery_max", 100.0)), 1.0)
        self.battery_ratio = self.battery / self.battery_max

        self.packages = hero.get("packages", []) or []

        self.last_delivered = self.delivered
        self.delivered = int(hero.get("delivered", self.delivered))
        self.step_no = int(obs.get("step_no", self.step_no))

        self.stations = []
        self.chargers = []
        self.warehouse = None
        for organ in frame_state.get("organs", []) or []:
            sub_type = int(organ.get("sub_type", 0))
            if sub_type == 1:
                self.warehouse = organ
            elif sub_type == 2:
                self.chargers.append(organ)
            elif sub_type == 3:
                self.stations.append(organ)

        self.npcs = frame_state.get("npcs", []) or []

        map_obj = obs.get("map_info", None)
        if isinstance(map_obj, dict):
            self.local_map = map_obj.get("map_info", None)
        else:
            self.local_map = map_obj

        self.env_legal_act = obs.get("legal_act", obs.get("legal_action", [1] * Config.ACTION_NUM))

        env_info = obs.get("env_info", {})
        self.max_step = max(int(env_info.get("max_step", self.max_step)), 1)

        self.prev_charge_count = self.charge_count
        self.charge_count = int(env_info.get("charger_count", self.charge_count))

        self.prev_warehouse_count = self.warehouse_count
        self.warehouse_count = int(env_info.get("warehouse_count", self.warehouse_count))

        self.nav_target_pos, self.target_visible = self._select_navigation_target()
        self.nav_dist = _l2_dist(self.cur_pos, self.nav_target_pos) if self.nav_target_pos is not None else None

        if self.chargers:
            self.charger_dist = min(_l2_dist(self.cur_pos, _safe_pos(ch)) for ch in self.chargers)
        else:
            self.charger_dist = None

        if self.npcs:
            self.min_npc_dist = min(_l2_dist(self.cur_pos, _safe_pos(npc)) for npc in self.npcs)
        else:
            self.min_npc_dist = 1e9

    def _select_navigation_target(self):
        target_ids = set(self.packages)
        target_stations = [s for s in self.stations if int(s.get("config_id", -1)) in target_ids]

        def nearest_pos(entities):
            if not entities:
                return None
            nearest = min(entities, key=lambda e: _l2_dist(self.cur_pos, _safe_pos(e, self.cur_pos)))
            return _safe_pos(nearest, self.cur_pos)

        if self.battery_ratio <= Config.CRITICAL_BATTERY_RATIO and self.chargers:
            return nearest_pos(self.chargers), 0.0

        if len(self.packages) == 0 and self.warehouse is not None:
            return _safe_pos(self.warehouse, self.cur_pos), 0.0

        if target_stations:
            return nearest_pos(target_stations), 1.0

        if self.battery_ratio <= Config.LOW_BATTERY_RATIO and self.chargers:
            return nearest_pos(self.chargers), 0.0

        if self.stations:
            return nearest_pos(self.stations), 0.0

        if self.warehouse is not None:
            return _safe_pos(self.warehouse, self.cur_pos), 0.0

        return None, 0.0

    def feature_process(self, env_obs, last_action):
        self.last_action = int(last_action)
        self._parse_obs(env_obs)

        # Hero features (5D)
        hero_feat = np.array(
            [
                self.battery_ratio,
                norm(len(self.packages), 3),
                norm(self.cur_pos[0], Config.MAX_COORD, Config.MIN_COORD),
                norm(self.cur_pos[1], Config.MAX_COORD, Config.MIN_COORD),
                norm(self.step_no, self.max_step),
            ],
            dtype=np.float32,
        )

        # Station features: target-first then nearest (7D * K)
        station_feat = self._build_station_features()

        # Charger features (6D * K)
        charger_feat = self._build_charger_features()

        # NPC features (5D * K)
        npc_feat = self._build_npc_features()

        # Legal mask from local map + env legal mask
        legal_action = self._get_legal_action()

        # Per-action quality (3D * ACTION_NUM)
        direction_quality = self._build_direction_quality(legal_action)

        indicators = np.array(
            [
                1.0 if len(self.packages) > 0 else 0.0,
                1.0 if self.battery_ratio < Config.LOW_BATTERY_RATIO else 0.0,
                float(self.target_visible),
                float(self.last_move_blocked),
            ],
            dtype=np.float32,
        )

        feature = np.concatenate(
            [
                hero_feat,
                station_feat,
                charger_feat,
                npc_feat,
                np.array(legal_action, dtype=np.float32),
                direction_quality,
                indicators,
            ]
        ).astype(np.float32)

        # Defensive shape guard.
        if feature.shape[0] < Config.FEATURE_LEN:
            feature = np.pad(feature, (0, Config.FEATURE_LEN - feature.shape[0]), mode="constant")
        elif feature.shape[0] > Config.FEATURE_LEN:
            feature = feature[: Config.FEATURE_LEN]

        reward = self._reward_process()
        return feature, legal_action, reward

    def _build_station_features(self):
        target_ids = set(self.packages)

        def station_key(st):
            pos = _safe_pos(st, self.cur_pos)
            is_target = int(st.get("config_id", -1)) in target_ids
            return (0 if is_target else 1, _l2_dist(self.cur_pos, pos))

        sorted_stations = sorted(self.stations, key=station_key)
        feat = []
        for i in range(Config.MAX_STATION_NUM):
            if i < len(sorted_stations):
                st = sorted_stations[i]
                st_pos = _safe_pos(st, self.cur_pos)
                is_target = int(st.get("config_id", -1)) in target_ids
                feat.append(_station_pos_feature(True, self.cur_pos, st_pos, is_target=is_target))
            else:
                feat.append(_station_pos_feature(False, self.cur_pos, self.cur_pos, is_target=False))
        return np.concatenate(feat).astype(np.float32)

    def _build_charger_features(self):
        sorted_chargers = sorted(self.chargers, key=lambda c: _l2_dist(self.cur_pos, _safe_pos(c, self.cur_pos)))
        cur_norm = norm(np.array(self.cur_pos, dtype=np.float32), Config.MAX_COORD, Config.MIN_COORD)
        feat = []
        for i in range(Config.MAX_CHARGER_NUM):
            if i < len(sorted_chargers):
                ch = sorted_chargers[i]
                ch_pos = _safe_pos(ch, self.cur_pos)
                rel = (ch_pos[0] - self.cur_pos[0], ch_pos[1] - self.cur_pos[1])
                dist = _l2_dist(self.cur_pos, ch_pos)
                feat.append(
                    np.array(
                        [
                            1.0,
                            norm(rel[0] / max(dist, 1e-4), 1.0, -1.0),
                            norm(rel[1] / max(dist, 1e-4), 1.0, -1.0),
                            norm(ch_pos[0], Config.MAX_COORD, Config.MIN_COORD),
                            norm(ch_pos[1], Config.MAX_COORD, Config.MIN_COORD),
                            norm(dist, Config.MAX_DIST),
                        ],
                        dtype=np.float32,
                    )
                )
            else:
                feat.append(
                    np.array(
                        [0.0, 0.5, 0.5, cur_norm[0], cur_norm[1], 0.0],
                        dtype=np.float32,
                    )
                )
        return np.concatenate(feat).astype(np.float32)

    def _build_npc_features(self):
        sorted_npcs = sorted(self.npcs, key=lambda n: _l2_dist(self.cur_pos, _safe_pos(n, self.cur_pos)))
        feat = []
        for i in range(Config.MAX_NPC_NUM):
            if i < len(sorted_npcs):
                npc = sorted_npcs[i]
                npc_pos = _safe_pos(npc, self.cur_pos)
                rel = (npc_pos[0] - self.cur_pos[0], npc_pos[1] - self.cur_pos[1])
                dist = _l2_dist(self.cur_pos, npc_pos)
                threat = 1.0 - norm(dist, 10.0)
                feat.append(
                    np.array(
                        [
                            1.0,
                            norm(rel[0] / max(dist, 1e-4), 1.0, -1.0),
                            norm(rel[1] / max(dist, 1e-4), 1.0, -1.0),
                            norm(dist, Config.MAX_DIST),
                            float(np.clip(threat, 0.0, 1.0)),
                        ],
                        dtype=np.float32,
                    )
                )
            else:
                feat.append(np.array([0.0, 0.5, 0.5, 0.0, 0.0], dtype=np.float32))
        return np.concatenate(feat).astype(np.float32)

    def _get_legal_action(self):
        if self.env_legal_act is None:
            env_mask = [1] * Config.ACTION_NUM
        else:
            env_mask = [int(x) for x in list(self.env_legal_act)[: Config.ACTION_NUM]]
            if len(env_mask) < Config.ACTION_NUM:
                env_mask.extend([1] * (Config.ACTION_NUM - len(env_mask)))

        map_mask = self._map_legal_actions()
        legal = [int(e and m) for e, m in zip(env_mask, map_mask)]

        if sum(legal) == 0:
            if sum(map_mask) > 0:
                legal = map_mask
            elif sum(env_mask) > 0:
                legal = env_mask
            else:
                legal = [1] * Config.ACTION_NUM

        self.legal_action = legal
        return legal

    def _map_legal_actions(self):
        if not self._map_available():
            return [1] * Config.ACTION_NUM

        cx = Config.LOCAL_CENTER
        cz = Config.LOCAL_CENTER
        mask = []
        for dx, dz in ACTION_DELTAS:
            mask.append(1 if self._is_move_legal_from(cx, cz, dx, dz) else 0)
        return mask

    def _map_available(self):
        if not isinstance(self.local_map, (list, tuple)):
            return False
        if len(self.local_map) == 0:
            return False
        if not isinstance(self.local_map[0], (list, tuple)):
            return False
        return True

    def _is_local_passable(self, lx, lz):
        if not self._map_available():
            return True
        h = len(self.local_map)
        w = len(self.local_map[0]) if h > 0 else 0
        if lx < 0 or lz < 0 or lx >= w or lz >= h:
            return False
        try:
            return int(self.local_map[lz][lx]) == 1
        except Exception:
            return False

    def _is_move_legal_from(self, lx, lz, dx, dz):
        nx = lx + dx
        nz = lz + dz
        if not self._is_local_passable(nx, nz):
            return False

        # Diagonal anti-corner rule.
        if abs(dx) == 1 and abs(dz) == 1:
            side_a = self._is_local_passable(lx + dx, lz)
            side_b = self._is_local_passable(lx, lz + dz)
            if not (side_a or side_b):
                return False

        return True

    def _clearance_ratio(self, action_id):
        if action_id < 0 or action_id >= Config.ACTION_NUM:
            return 0.0
        if not self._map_available():
            return 1.0

        dx, dz = ACTION_DELTAS[action_id]
        lx = Config.LOCAL_CENTER
        lz = Config.LOCAL_CENTER

        clear = 0
        for _ in range(Config.CLEARANCE_STEPS):
            if not self._is_move_legal_from(lx, lz, dx, dz):
                break
            lx += dx
            lz += dz
            clear += 1

        return clear / max(Config.CLEARANCE_STEPS, 1)

    def _target_alignment(self, action_id):
        if action_id < 0 or action_id >= Config.ACTION_NUM:
            return 0.5
        if self.nav_target_pos is None:
            return 0.5

        dx, dz = ACTION_DELTAS[action_id]
        act_vec = np.array([dx, dz], dtype=np.float32)
        act_norm = np.linalg.norm(act_vec)
        if act_norm < 1e-6:
            return 0.5

        tgt_vec = np.array(
            [self.nav_target_pos[0] - self.cur_pos[0], self.nav_target_pos[1] - self.cur_pos[1]],
            dtype=np.float32,
        )
        tgt_norm = np.linalg.norm(tgt_vec)
        if tgt_norm < 1e-6:
            return 1.0

        cos_sim = float(np.dot(act_vec / act_norm, tgt_vec / tgt_norm))
        return norm(cos_sim, 1.0, -1.0)

    def _build_direction_quality(self, legal_action):
        feats = []
        for action_id in range(Config.ACTION_NUM):
            legal = float(legal_action[action_id])
            clearance = self._clearance_ratio(action_id)
            alignment = self._target_alignment(action_id)
            feats.extend([legal, clearance, alignment])
        return np.array(feats, dtype=np.float32)

    def _reward_process(self):
        reward = 0.0

        # Sparse delivery reward.
        newly_delivered = max(0, self.delivered - self.last_delivered)
        if newly_delivered > 0:
            reward += Config.DELIVERY_REWARD * newly_delivered

        # Time pressure.
        reward += Config.STEP_PENALTY

        # Penalize wall bumping / invalid repeated moves.
        if self.last_move_blocked > 0.5:
            reward += Config.STUCK_PENALTY

        # Progress reward toward current navigation target.
        if self.prev_nav_dist is not None and self.nav_dist is not None:
            progress = np.clip(self.prev_nav_dist - self.nav_dist, -2.0, 2.0)
            reward += Config.PROGRESS_SCALE * progress

        # Under low battery, reward moving toward charger.
        if (
            self.battery_ratio < Config.LOW_BATTERY_RATIO
            and self.prev_charger_dist is not None
            and self.charger_dist is not None
        ):
            supply_progress = np.clip(self.prev_charger_dist - self.charger_dist, -2.0, 2.0)
            reward += Config.SUPPLY_PROGRESS_SCALE * supply_progress

        # Risk penalty near NPCs.
        if self.min_npc_dist <= Config.NPC_DANGER_DIST:
            reward += Config.NPC_DANGER_PENALTY
        elif self.min_npc_dist <= Config.NPC_WARN_DIST:
            reward += Config.NPC_WARN_PENALTY

        # Exploration bonus.
        if self.cur_pos not in self.visited_cells:
            reward += Config.EXPLORATION_BONUS
        self.visited_cells.add(self.cur_pos)

        # Reward successful low-battery charge behavior.
        if self.charge_count > self.prev_charge_count and self.prev_battery_ratio < Config.LOW_BATTERY_RATIO:
            reward += Config.CHARGE_BONUS

        # Reward returning to warehouse when package is empty.
        if self.warehouse_count > self.prev_warehouse_count and self.prev_package_count == 0:
            reward += Config.WAREHOUSE_BONUS

        # Update short-term memory for next step shaping.
        self.prev_nav_dist = self.nav_dist
        self.prev_charger_dist = self.charger_dist
        self.prev_package_count = len(self.packages)
        self.prev_battery_ratio = self.battery_ratio

        return [float(reward)]

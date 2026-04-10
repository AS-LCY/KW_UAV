#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Drone Delivery PPO configuration.
"""


class Config:
    # Action/value space
    ACTION_NUM = 8
    LABEL_SIZE_LIST = [ACTION_NUM]
    LEGAL_ACTION_SIZE_LIST = LABEL_SIZE_LIST.copy()
    VALUE_NUM = 1

    # Feature dimensions
    HERO_STATE_DIM = 5
    STATION_DIM = 7 * 3
    CHARGER_DIM = 6 * 2
    NPC_DIM = 5 * 2
    LEGAL_ACT_DIM = ACTION_NUM
    DIRECTION_QUALITY_DIM = ACTION_NUM * 3
    INDICATOR_DIM = 4

    FEATURES = [
        HERO_STATE_DIM,
        STATION_DIM,
        CHARGER_DIM,
        NPC_DIM,
        LEGAL_ACT_DIM,
        DIRECTION_QUALITY_DIM,
        INDICATOR_DIM,
    ]
    FEATURE_SPLIT_SHAPE = FEATURES
    FEATURE_LEN = sum(FEATURES)
    DIM_OF_OBSERVATION = FEATURE_LEN

    # Structured feature configuration
    MAX_STATION_NUM = 3
    MAX_CHARGER_NUM = 2
    MAX_NPC_NUM = 2
    LOCAL_MAP_SIZE = 21
    LOCAL_CENTER = LOCAL_MAP_SIZE // 2
    CLEARANCE_STEPS = 3

    # PPO hyperparameters
    GAMMA = 0.995
    LAMDA = 0.95
    INIT_LEARNING_RATE_START = 2.5e-4
    BETA_START = 0.01
    CLIP_PARAM = 0.2
    VF_COEF = 0.5
    GRAD_CLIP_RANGE = 0.5
    USE_GRAD_CLIP = True
    NUMB_HEAD = 1

    # Reward shaping
    DELIVERY_REWARD = 1.2
    STEP_PENALTY = -0.001
    STUCK_PENALTY = -0.03
    PROGRESS_SCALE = 0.01
    SUPPLY_PROGRESS_SCALE = 0.008
    EXPLORATION_BONUS = 0.002
    CHARGE_BONUS = 0.08
    WAREHOUSE_BONUS = 0.06
    NPC_DANGER_DIST = 2.0
    NPC_WARN_DIST = 4.0
    NPC_DANGER_PENALTY = -0.08
    NPC_WARN_PENALTY = -0.03
    LOW_BATTERY_RATIO = 0.3
    CRITICAL_BATTERY_RATIO = 0.2

    # Geometry constants
    MIN_COORD = -128
    MAX_COORD = 128
    MAX_DIST = 1.41 * 128

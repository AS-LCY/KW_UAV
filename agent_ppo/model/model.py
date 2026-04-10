#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Drone Delivery policy network.
"""


import torch
import torch.nn as nn
from agent_ppo.conf.conf import Config


def make_fc_layer(in_features: int, out_features: int, gain: float = 1.0):
    fc = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(fc.weight, gain=gain)
    nn.init.zeros_(fc.bias)
    return fc


class MLP(nn.Module):
    def __init__(
        self,
        fc_feat_dim_list: list,
        name: str,
        non_linearity: nn.Module = nn.ReLU,
        non_linearity_last: bool = False,
    ):
        super().__init__()
        self.fc_layers = nn.Sequential()
        for i in range(len(fc_feat_dim_list) - 1):
            fc = make_fc_layer(fc_feat_dim_list[i], fc_feat_dim_list[i + 1], gain=(2 ** 0.5))
            self.fc_layers.add_module(f"{name}_fc{i + 1}", fc)
            if i + 1 < len(fc_feat_dim_list) - 1 or non_linearity_last:
                self.fc_layers.add_module(f"{name}_relu{i + 1}", non_linearity())

    def forward(self, x):
        return self.fc_layers(x)


class Model(nn.Module):
    """Deeper actor-critic model with separated policy/value encoders."""

    def __init__(self, device=None):
        super().__init__()
        self.model_name = "drone_delivery"
        self.device = device

        feature_len = Config.FEATURE_LEN
        action_num = Config.ACTION_NUM
        value_num = Config.VALUE_NUM

        # Shared feature encoder.
        self.backbone = MLP([feature_len, 128, 128], "backbone", non_linearity_last=True)

        # Split heads for policy/value to reduce interference.
        self.actor_encoder = MLP([128, 64], "actor", non_linearity_last=True)
        self.critic_encoder = MLP([128, 64], "critic", non_linearity_last=True)

        self.actor_head = make_fc_layer(64, action_num, gain=0.01)
        self.critic_head = make_fc_layer(64, value_num, gain=0.01)

    def forward(self, s, inference=False):
        feat = s.to(torch.float32)
        hidden = self.backbone(feat)

        actor_hidden = self.actor_encoder(hidden)
        critic_hidden = self.critic_encoder(hidden)

        logits = self.actor_head(actor_hidden)
        value = self.critic_head(critic_hidden)
        return [logits, value]

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()

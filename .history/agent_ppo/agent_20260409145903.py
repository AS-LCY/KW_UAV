#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Drone Delivery Agent class. Inherits BaseAgent, implements PPO inference, training, and model save/load.
智运无人机 Agent 主类。继承 BaseAgent，实现 PPO 推理、训练、存取模型。

Data flow / 数据流总览:
1) env_obs -> observation_process -> ObsData(feature, legal_action)
2) ObsData -> predict -> ActData(action/prob/value)
3) episode samples -> learn -> PPO 参数更新

"""


import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

import numpy as np
from kaiwudrl.interface.agent import BaseAgent

from agent_ppo.algorithm.algorithm import Algorithm
from agent_ppo.conf.conf import Config
from agent_ppo.feature.definition import ActData, ObsData
from agent_ppo.feature.preprocessor import Preprocessor
from agent_ppo.model.model import Model


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        """Initialize model/optimizer/algorithm stack.

        初始化策略网络、优化器与 PPO 算法对象。
        """
        torch.manual_seed(0)
        self.device = device
        self.model = Model(device).to(self.device)
        self.optimizer = torch.optim.Adam(
            params=self.model.parameters(),
            lr=Config.INIT_LEARNING_RATE_START,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        self.algorithm = Algorithm(self.model, self.optimizer, self.device, logger, monitor)
        self.preprocessor = Preprocessor()
        # Save previous action for feature/reward engineering in preprocessor.
        # 保存上一帧动作，供特征/奖励处理使用。
        self.last_action = -1
        super().__init__(agent_type, device, logger, monitor)

    def reset(self, env_obs=None):
        """Reset per-episode state before a new episode starts.

        每局开始前重置状态。
        Args:
            env_obs: reserved by framework, unused here.
                平台保留字段，这里不使用。
        """
        self.preprocessor.reset()
        self.last_action = -1

    def _forward(self, feature, legal_action):
        """Run actor-critic forward pass without gradients.

        无梯度前向推理，返回 (logits, value)。
        Args:
            feature: shape [FEATURE_LEN], float list/ndarray.
                观测特征，形状为 [FEATURE_LEN]。
            legal_action: shape [ACTION_NUM], binary mask.
                合法动作掩码，形状为 [ACTION_NUM]。
        Returns:
            logits: shape [ACTION_NUM].
                每个动作的未归一化分数。
            value: shape [VALUE_NUM].
                当前状态价值估计。
        """
        self.model.set_eval_mode()
        obs_t = (
            torch.tensor(np.array([feature]), dtype=torch.float32).view(1, Config.DIM_OF_OBSERVATION).to(self.device)
        )
        with torch.no_grad():
            logits, value = self.model(obs_t, inference=True)
        return logits.cpu().numpy()[0], value.cpu().numpy()[0]

    def predict(self, list_obs_data):
        """Training-time inference with stochastic exploration.

        训练时推理：按概率采样动作（探索）。
        Notes:
            - action: stochastic sample for on-policy data collection.
              action: 采样动作，用于训练采样。
            - d_action: greedy argmax action for evaluation fallback.
              d_action: 贪心动作，用于评估或回退。
        """
        feature = list_obs_data[0].feature
        legal_action = list_obs_data[0].legal_action

        logits, value = self._forward(feature, legal_action)
        legal_np = np.array(legal_action, dtype=np.float32)
        prob = self._legal_soft_max(logits, legal_np)
        action = self._legal_sample(prob, use_max=False)
        d_action = self._legal_sample(prob, use_max=True)

        return [ActData(action=[action], d_action=[d_action], prob=list(prob), value=value)]

    def exploit(self, env_obs):
        """Evaluation-time inference using greedy policy.

        评估时推理：贪心选最大概率动作（利用）。
        """
        obs_data, _ = self.observation_process(env_obs)
        if obs_data is None:
            return 0
        act_data = self.predict([obs_data])
        return self.action_process(act_data[0], is_stochastic=False)

    def learn(self, list_sample_data):
        """Delegate PPO update to Algorithm.learn.

        委托给 Algorithm 执行 PPO 更新。
        """
        return self.algorithm.learn(list_sample_data)

    def observation_process(self, env_obs):
        """Convert env observation into model-friendly structures.

        将原始环境观测转换为 ObsData + remain_info。
        Returns:
            ObsData:
                feature: list[float], length = Config.DIM_OF_OBSERVATION.
                legal_action: list[int], length = Config.ACTION_NUM.
            remain_info:
                extra fields for workflow/debug (reward snapshot here).
                保留给工作流/调试的额外信息（这里存当前奖励快照）。
        """
        feature, legal_action, reward = self.preprocessor.feature_process(env_obs, self.last_action)
        remain_info = {"reward": reward}
        return (
            ObsData(feature=list(feature), legal_action=legal_action),
            remain_info,
        )

    def action_process(self, act_data, is_stochastic=True):
        """Extract environment action id from ActData.

        从 ActData 提取整数动作，并更新 last_action。
        Args:
            is_stochastic=True: use sampled action for training.
                True 表示训练采样动作；False 表示贪心动作。
        """
        action = act_data.action if is_stochastic else act_data.d_action
        self.last_action = int(action[0])
        return self.last_action

    def save_model(self, path=None, id="1"):
        """Save model parameters to checkpoint file."""
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        state = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
        torch.save(state, model_file_path)
        self.logger.info(f"save model {model_file_path} successfully")

    def load_model(self, path=None, id="1"):
        """Load model parameters from checkpoint file."""
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        self.model.load_state_dict(torch.load(model_file_path, map_location=self.device))
        self.logger.info(f"load model {model_file_path} successfully")

    def _legal_soft_max(self, logits, legal_action):
        """Masked softmax over legal actions.

        对 logits 应用合法动作掩码并计算归一化概率。
        Formula / 公式:
            masked_logits = logits - huge * (1 - legal_action)
            prob = softmax(masked_logits) on legal entries
        This keeps illegal actions near zero probability.
        该处理会将非法动作概率压到接近 0。
        """
        _w, _e = 1e20, 1e-5
        tmp = logits - _w * (1.0 - legal_action)
        tmp_max = np.max(tmp, keepdims=True)
        tmp = np.clip(tmp - tmp_max, -_w, 1)
        tmp = (np.exp(tmp) + _e) * legal_action
        return tmp / (np.sum(tmp, keepdims=True) * 1.00001)

    def _legal_sample(self, probs, use_max=False):
        """Select action from probabilities.

        从概率分布中采样（或取最大值）。
        use_max=False: multinomial sample (exploration)
        use_max=True: argmax (exploitation)
        """
        if use_max:
            return int(np.argmax(probs))
        return int(np.argmax(np.random.multinomial(1, probs, size=1)))

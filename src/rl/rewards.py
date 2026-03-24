# src/rl/rewards.py
"""
Healthcare-Inspired Reward Function
=====================================
Actions : 0=no_alert  1=low  2=medium  3=high  4=critical
Labels  : 0=normal    1=deteriorating

Design philosophy
─────────────────
• Reward correct alerting proportional to alert severity.
• Penalise false alarms (unnecessary alerts during normal state).
• Heavily penalise missed deterioration (the costliest clinical error).
• Give a small bonus for appropriate suppression (no alert when normal).
• Penalise under-escalation (raising a low alert during critical state).
"""

from __future__ import annotations
from typing import Dict, Any


class RewardCalculator:
    """
    Computes scalar reward given action, current deterioration state,
    and (optionally) predicted deterioration probability.
    """

    def __init__(self, cfg: Dict[str, Any]):
        r = cfg.get("rewards", {})
        self.correct_no_alert            = r.get("correct_no_alert", 0.1)
        self.correct_low_alert           = r.get("correct_low_alert", 0.2)
        self.correct_medium_alert        = r.get("correct_medium_alert", 0.5)
        self.correct_high_alert          = r.get("correct_high_alert", 1.0)
        self.correct_critical_alert      = r.get("correct_critical_alert", 2.0)
        self.false_alarm_penalty         = r.get("false_alarm_penalty", -0.5)
        self.missed_deterioration_penalty= r.get("missed_deterioration_penalty", -2.0)
        self.late_alert_penalty          = r.get("late_alert_penalty", -0.3)
        self.escalation_bonus            = r.get("escalation_bonus", 0.1)

        # Correct reward per action when label == 1
        self._correct_alert_rewards = {
            0: self.missed_deterioration_penalty,  # no alert during deterioration
            1: self.correct_low_alert,
            2: self.correct_medium_alert,
            3: self.correct_high_alert,
            4: self.correct_critical_alert,
        }

    def compute(
        self,
        action:           int,
        label:            int,            # ground-truth: 0=normal, 1=deteriorating
        det_prob:         float = 0.0,    # LSTM predicted probability
        steps_since_onset:int   = 0,      # how long ago deterioration started
    ) -> float:
        """
        Compute immediate reward.

        Parameters
        ----------
        action            : agent's chosen alert level (0-4)
        label             : ground-truth deterioration indicator
        det_prob          : LSTM-predicted deterioration probability
        steps_since_onset : >0 means we are in a confirmed deterioration episode
        """
        if label == 0:
            # Normal state
            if action == 0:
                return self.correct_no_alert
            else:
                # False alarm — penalty scaled by alert level
                return self.false_alarm_penalty * action

        else:
            # Deteriorating state
            base = self._correct_alert_rewards[action]

            # Late-alert penalty: if deterioration has been going on > 10 steps
            # and the agent hasn't escalated beyond level 1
            if steps_since_onset > 10 and action <= 1:
                base += self.late_alert_penalty

            # Escalation bonus: det_prob is high and agent picks high action
            if det_prob >= 0.7 and action >= 3:
                base += self.escalation_bonus

            return float(base)

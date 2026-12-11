# -*- coding: utf-8 -*-
"""
Risk stratification: assign risk tiers based on Platt-calibrated M4 probability.
Locked training-derived boundaries:
  Low Risk:          <= 0.217
  Intermediate Risk: > 0.217 to <= 0.725
  High Risk:         > 0.725
"""

from feature_config import RISK_THRESHOLDS

RISK_COLORS = {
    'low-risk': '#2ecc71',
    'intermediate-risk': '#f39c12',
    'high-risk': '#e74c3c',
}

RISK_LABELS = {
    'low-risk': 'Low Risk',
    'intermediate-risk': 'Intermediate Risk',
    'high-risk': 'High Risk',
}


def assign_risk_level(calibrated_prob, thresholds=None):
    """Assign risk tier for a single calibrated probability."""
    if thresholds is None:
        thresholds = RISK_THRESHOLDS
    low_t = thresholds['low']
    high_t = thresholds['high']

    if calibrated_prob <= low_t:
        level = 'low-risk'
        score = 1
    elif calibrated_prob <= high_t:
        level = 'intermediate-risk'
        score = 2
    else:
        level = 'high-risk'
        score = 3

    return {
        'level': level,
        'label': RISK_LABELS[level],
        'score': score,
        'color': RISK_COLORS[level],
    }


def assign_risk_levels_batch(probs, thresholds=None):
    """Vectorized risk assignment for an array of calibrated probabilities."""
    return [assign_risk_level(p, thresholds) for p in probs]


def get_risk_html(result):
    """Generate styled HTML for risk tier display."""
    color = result['color']
    level_label = result['label']
    return f"""
    <div style="
        background-color: {color}; color: white; padding: 10px 20px;
        border-radius: 6px; text-align: center; font-size: 26px;
        font-weight: 700; margin: 2px 0; letter-spacing: 0.5px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.12);
    ">
        Risk Level: {level_label}
    </div>
    """

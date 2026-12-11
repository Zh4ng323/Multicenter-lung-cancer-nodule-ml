# -*- coding: utf-8 -*-
"""
Illustrative risk-tier workflow guidance HTML generator.
Prototype workflow text is illustrative only and has not been clinically evaluated.
"""

from risk_stratifier import RISK_COLORS

_GUIDANCE = {
    'low-risk': """
      <div style="margin:0 0 5px 0; font-size:15px; font-weight:700;">🟢 Low Risk (≤ 0.217) — Guideline-Concordant Surveillance</div>
      <div style="margin:2px 0; line-height:1.5;"><b>CT Follow-up:</b> Maintain scheduled guideline-based CT surveillance; low score never excludes malignancy alone</div>
      <div style="margin:2px 0; line-height:1.5;"><b>Lifestyle:</b> Avoid tobacco/fumes; regular exercise; balanced diet; adequate sleep</div>
      <div style="margin:2px 0; line-height:1.5;"><b>Alert:</b> Persistent cough &gt; 2 weeks or new symptoms → respiratory clinic</div>
    """,

    'intermediate-risk': """
      <div style="margin:0 0 5px 0; font-size:15px; font-weight:700;">🟡 Intermediate Risk (0.217–0.725) — Close Radiological Review</div>
      <div style="margin:2px 0; line-height:1.5;"><b>Workup:</b> Integrate with thoracic CT morphology and clinical–CT models (Mayo/Brock/PKUPH)</div>
      <div style="margin:2px 0; line-height:1.5;"><b>Lifestyle:</b> Smoking cessation; respiratory protection on high-pollution days; monitor symptoms</div>
      <div style="margin:2px 0; line-height:1.5;"><b>Alert:</b> Nodule growth, cough &gt; 3 weeks, haemoptysis, or weight loss → specialist review</div>
    """,

    'high-risk': """
      <div style="margin:0 0 5px 0; font-size:15px; font-weight:700;">🔴 High Risk (&gt; 0.725) — Prompt Specialist Evaluation</div>
      <div style="margin:2px 0; line-height:1.5;"><b>Workup:</b> Prioritise thoracic multidisciplinary review, PET-CT, or diagnostic biopsy per guidelines</div>
      <div style="margin:2px 0; line-height:1.5;"><b>Lifestyle:</b> Permanent smoking cessation; avoid respiratory irritants; specialist-guided care</div>
      <div style="margin:2px 0; line-height:1.5;"><b>Red-Flag:</b> Haemoptysis, chest pain, dyspnoea, or rapid weight loss → urgent clinical assessment</div>
    """,
}

_PLACEHOLDER = (
    '<div style="color:#999; font-size:15px; text-align:center; padding:10px;">'
    'Illustrative workflow guidance will appear after prediction...</div>'
)


def get_guidance_html(risk_level: str) -> str:
    """Return styled HTML guidance for the given risk tier."""
    if risk_level == 'medium-risk':
        risk_level = 'intermediate-risk'
    if not risk_level or risk_level not in _GUIDANCE:
        return _PLACEHOLDER

    color = RISK_COLORS.get(risk_level, '#999')
    content = _GUIDANCE[risk_level]

    return (
        f'<div style="border:1px solid #d0d7de; border-radius:6px; padding:8px 10px; '
        f'margin-top:2px; font-size:14px; line-height:1.45; background:#fafbfc;">'
        f'<div style="background:{color}; color:white; padding:4px 10px; border-radius:4px; '
        f'font-size:15px; font-weight:700; margin-bottom:6px; letter-spacing:0.2px; '
        f'white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">'
        f'Illustrative Workflow Guidance'
        f'<span style="font-weight:400; font-size:12px; opacity:0.92; margin-left:8px;">'
        f'Research prototype · Reference only</span>'
        f'</div>'
        f'{content}'
        f'</div>'
    )

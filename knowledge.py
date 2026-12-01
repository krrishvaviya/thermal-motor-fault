
import numpy as np
from html import escape

SAFETY = (
    'Isolate and lock out the motor before touching or opening it. '
    'Inspection and repair should be performed by a qualified technician.'
)

CSS = (
    '<style>'
    'div[data-testid="stHorizontalBlock"]>div:nth-child(1){position:sticky;top:3.5rem;align-self:flex-start;}'
    '.alert-box{padding:14px 16px;border-radius:10px;color:white;border:3px solid #ffeb3b;'
    'animation:blink 0.9s infinite;margin-bottom:8px;}'
    '.sev-moderate{background:#ef6c00;}'
    '.sev-high{background:#c62828;}'
    '.sev-critical{background:#7f0000;}'
    '.warn-box{background:#f9a825;color:#1b1b1b;padding:12px 16px;border-radius:10px;margin-bottom:8px;}'
    '.ok-box{background:#2e7d32;color:white;padding:12px 16px;border-radius:10px;margin-bottom:8px;}'
    '.alert-title{font-size:24px;font-weight:bold;}'
    '.card{background:rgba(128,128,128,0.15);padding:10px 14px;border-radius:10px;'
    'margin-bottom:8px;font-size:14px;}'
    '.card h4{margin:0 0 4px 0;font-size:15px;}'
    '.card p{margin:0 0 4px 0;}'
    '.card ul,.card ol{margin:0;padding-left:20px;}'
    '.metrics{display:flex;gap:8px;margin-bottom:8px;}'
    '.metrics div{flex:1;background:rgba(128,128,128,0.15);border-radius:8px;'
    'padding:8px;text-align:center;}'
    '.metrics span{display:block;font-size:12px;opacity:0.8;}'
    '.metrics b{font-size:22px;}'
    '.safe{margin-top:6px;font-weight:bold;}'
    '.disclaimer{font-size:12px;opacity:0.8;margin-top:8px;}'
    '@keyframes blink{50%{opacity:0.6;}}'
    '</style>'
)

# This dataset supports only two classification labels:
# Healthy and Corroded bearing.
BEARING = {
    'title': 'Possible corroded bearing fault',
    'component': 'Bearing (suspected from the model classification)',
    'causes': [
        'Moisture or humidity entering the bearing',
        'Old, insufficient or contaminated lubricant',
        'Poor sealing or contamination from dust and dirt',
        'Corrosion developing during long periods of inactivity',
        'Bearing wear or unsuitable operating conditions',
    ],
    'actions': [
        'Arrange a bearing inspection by a qualified maintenance technician',
        'Check for abnormal bearing noise and vibration',
        'Inspect lubrication condition and bearing seals',
        'Check shaft alignment and mechanical loading',
        'Replace the bearing if inspection confirms corrosion or damage',
        'Use the lubricant and maintenance interval recommended by the manufacturer',
    ],
    'outlook': (
        'Bearing corrosion or damage can increase friction, vibration and heat. '
        'If confirmed and left unattended, it may eventually cause bearing seizure '
        'and secondary motor damage.'
    ),
}

HEALTHY = {
    'title': 'No bearing fault detected',
    'component': 'No fault identified by the current classification model',
    'causes': [],
    'actions': [
        'Continue routine motor inspection and preventive maintenance',
        'Monitor operating temperature, vibration and bearing noise',
        'Keep cooling passages and ventilation areas clean',
        'Repeat the inspection if unusual noise, vibration or heating appears',
    ],
    'outlook': (
        'The model classified this image as healthy. This does not guarantee '
        'that every motor component is fault-free.'
    ),
}

GENERIC = {
    'title': 'Possible thermal abnormality',
    'component': 'Physical component not identified',
    'causes': [
        'Possible excessive mechanical or electrical loading',
        'Possible cooling or ventilation problem',
        'Possible mechanical wear or friction',
    ],
    'actions': [
        'Check the motor operating load and operating conditions',
        'Inspect ventilation openings and cooling arrangements',
        'Check for unusual noise or vibration',
        'Arrange a detailed inspection by a qualified technician',
    ],
    'outlook': (
        'A thermal abnormality requires further inspection. '
        'The image alone cannot establish its exact cause.'
    ),
}


def get_info(issue, label, zone):
    """
    Return diagnostic information.

    Important:
    The current model classifies healthy vs corroded bearing.
    It does not identify the physical location of a damaged component.
    'zone' is only an approximate image region.
    """

    normalized_label = str(label).strip().lower()

    if normalized_label == 'corroded':
        return BEARING

    if normalized_label == 'healthy':
        return HEALTHY

    if issue == 'overheat':
        return GENERIC

    return GENERIC


def severity(temp, warn_t, crit_t):
    """Determine severity using the supplied numerical thresholds."""
    if temp >= crit_t:
        return 'CRITICAL'
    if temp >= warn_t:
        return 'HIGH'
    return 'MODERATE'


def predict_trend(hist, crit_t):
    """
    hist = list of (seconds, relative heat intensity).

    Returns:
        slope in relative intensity units per minute,
        explanatory text.

    These values are not actual degrees Celsius.
    """

    if len(hist) < 8 or hist[-1][0] - hist[0][0] < 3:
        return (
            None,
            'Collecting data. A trend needs a video or live feed running '
            'for a few seconds.'
        )

    data = hist[-60:]

    t = np.array([p[0] for p in data], dtype=float)
    y = np.array([p[1] for p in data], dtype=float)

    slope = float(np.polyfit(t, y, 1)[0]) * 60
    now = float(y[-5:].mean())

    if now >= crit_t:
        return (
            slope,
            'The relative heat-intensity score has reached the configured '
            'critical threshold. Inspect the motor and operating conditions.'
        )

    if slope > 0.5:
        units = (crit_t - now) / slope

        return (
            slope,
            f'Relative heat intensity is rising by approximately '
            f'{slope:.1f} units per minute. If this trend continues, '
            f'it may reach the configured threshold in about {units:.0f} minutes.'
        )

    if slope < -0.5:
        return (
            slope,
            f'Relative heat intensity is falling by approximately '
            f'{abs(slope):.1f} units per minute.'
        )

    return (
        slope,
        'Relative heat intensity has remained approximately steady '
        'over the observed period.'
    )


def risk_level(confirmed, temp, warn_t, crit_t, slope):
    """
    Calculate an application risk indicator.

    This is a project-defined indicator, not a validated probability
    of motor failure.
    """

    score = 0

    if confirmed:
        score += 2

    if temp >= crit_t:
        score += 2
    elif temp >= warn_t:
        score += 1

    if slope is not None and slope > 0.5:
        score += 1

    if score >= 4:
        return 'HIGH'

    if score >= 2:
        return 'MEDIUM'

    return 'LOW'


def _metrics(temp, conf, risk):
    return (
        '<div class="metrics">'
        f'<div><span>Relative heat score</span><b>{temp:.0f}</b></div>'
        f'<div><span>AI confidence</span><b>{conf:.0%}</b></div>'
        f'<div><span>Project risk indicator</span><b>{risk}</b></div>'
        '</div>'
    )


def _items(tag, items):
    return (
        f'<{tag}>'
        + ''.join(f'<li>{escape(str(x))}</li>' for x in items)
        + f'</{tag}>'
    )


def panel_html(kind, sev, info, label, zone, conf, temp, risk, pred):
    """
    kind: normal | checking | alert

    The displayed zone is an image region, not a confirmed motor component.
    """

    pred_card = (
        '<div class="card"><h4>Trend analysis</h4>'
        f'<p>{escape(str(pred))}</p></div>'
    )

    disclaimer = (
        '<div class="disclaimer">'
        'Note: The model uses image classification. The heat score is based '
        'on image intensity, not calibrated temperature in degrees Celsius. '
        'Physical component location and fault cause require further inspection.'
        '</div>'
    )

    if kind == 'normal':
        return (
            '<div class="ok-box"><div class="alert-title">NORMAL</div>'
            '<div>No corroded-bearing fault detected by the model.</div></div>'
            + _metrics(temp, conf, risk)
            + pred_card
            + disclaimer
        )

    if kind == 'checking':
        return (
            '<div class="warn-box"><div class="alert-title">CHECKING</div>'
            '<div>Possible abnormality seen. Confirming over the next frames...</div></div>'
            + _metrics(temp, conf, risk)
            + pred_card
            + disclaimer
        )

    safe_severity = str(sev).upper()
    if safe_severity not in ('MODERATE', 'HIGH', 'CRITICAL'):
        safe_severity = 'MODERATE'

    title = escape(str(info.get('title', GENERIC['title'])))
    component = escape(str(info.get('component', GENERIC['component'])))
    safe_zone = escape(str(zone))
    outlook = escape(str(info.get('outlook', GENERIC['outlook'])))

    return (
        f'<div class="alert-box sev-{safe_severity.lower()}">'
        f'<div class="alert-title">{safe_severity} ALERT</div>'
        f'<div>{title}</div></div>'
        + _metrics(temp, conf, risk)
        + '<div class="card"><h4>Model diagnosis</h4>'
        f'<p><b>{component}</b></p>'
        f'<p>Approximate image region: {safe_zone}</p>'
        '<p>This region is not a confirmed physical component location.</p></div>'
        + '<div class="card"><h4>Possible causes</h4>'
        + _items('ul', info.get('causes', []))
        + '</div>'
        + '<div class="card"><h4>Recommended actions</h4>'
        + _items('ol', info.get('actions', []))
        + f'<p class="safe">{SAFETY}</p></div>'
        + '<div class="card"><h4>Trend and outlook</h4>'
        f'<p>{escape(str(pred))}</p>'
        f'<p>{outlook}</p></div>'
        + disclaimer
    )

import numpy as np

SAFETY = 'Isolate and lock out the motor before touching or opening it.'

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
    '@keyframes blink{50%{opacity:0.6;}}'
    '</style>')

BEARING = {
    'title': 'Bearing corrosion fault',
    'component': 'Motor bearing (corroded)',
    'causes': [
        'Moisture or humidity reaching the bearing',
        'Old, dry or contaminated grease',
        'Poor sealing or long idle periods',
    ],
    'actions': [
        'Reduce the load, or stop the motor if the temperature keeps rising',
        'Check for bearing noise and vibration',
        'Replace the bearing and clean the housing',
        'Re-grease with the correct grease and check the seals',
    ],
    'outlook': ('Corrosion raises friction, heat and vibration. If ignored, '
                'the bearing can seize and damage the shaft and windings.'),
}

ZONES = {
    'Left end bearing / end cover': {
        'title': 'Overheating at the left end bearing / end cover',
        'component': 'Left end bearing / end cover',
        'causes': [
            'Too little or too much grease',
            'Worn or damaged bearing',
            'Shaft misalignment or belt over-tension',
            'Blocked airflow near the end cover',
        ],
        'actions': [
            'Check the bearing for noise and vibration',
            'Check coupling alignment and belt tension',
            'Clean the vents and the end cover',
            'Re-grease or replace the bearing',
        ],
        'outlook': 'Bearing heat usually keeps rising as wear grows and can end in seizure.',
    },
    'Right end bearing / shaft side': {
        'title': 'Overheating at the right end bearing / shaft side',
        'component': 'Right end bearing / shaft side',
        'causes': [
            'Excess radial load or belt tension on the shaft',
            'Misaligned coupling',
            'Worn bearing or dry grease',
            'Overloaded driven machine',
        ],
        'actions': [
            'Reduce the load until the cause is found',
            'Check coupling alignment and the driven machine',
            'Measure shaft vibration',
            'Re-grease or replace the bearing',
        ],
        'outlook': 'Load-side bearings fail faster under overload and can seize if left running.',
    },
    'Stator winding / motor body': {
        'title': 'Overheating of the stator winding / motor body',
        'component': 'Stator winding / motor body',
        'causes': [
            'Overload or too many starts',
            'Blocked cooling fins or failed cooling fan',
            'Low or unbalanced supply voltage',
            'Insulation breakdown or a turn-to-turn short',
        ],
        'actions': [
            'Compare the load current with the nameplate value',
            'Clean the cooling fins and check the fan',
            'Measure the supply voltage on all three phases',
            'After switching off, test the winding insulation resistance',
        ],
        'outlook': ('Sustained winding heat ages the insulation quickly and can end '
                    'in a short circuit or a burnt winding.'),
    },
}

GENERIC = {
    'title': 'Thermal fault',
    'component': 'Not identified',
    'causes': ['Overload', 'Poor cooling', 'Mechanical wear'],
    'actions': [
        'Reduce the load and watch the temperature',
        'Inspect the motor visually and by sound',
        'Call a maintenance technician',
    ],
    'outlook': 'An unresolved thermal fault usually gets worse with time.',
}


def get_info(issue, label, zone):
    if issue == 'overheat':
        return ZONES.get(zone, GENERIC)
    if label == 'corroded':
        return BEARING
    info = dict(GENERIC)
    info['title'] = f'{label} fault'
    return info


def severity(temp, warn_t, crit_t):
    if temp >= crit_t:
        return 'CRITICAL'
    if temp >= warn_t:
        return 'HIGH'
    return 'MODERATE'


def predict_trend(hist, crit_t):
    """hist = list of (seconds, estimated temperature). Returns (slope C/min, text)."""
    if len(hist) < 8 or hist[-1][0] - hist[0][0] < 3:
        return None, 'Collecting data. A trend needs a video or live feed running for a few seconds.'
    data = hist[-60:]
    t = np.array([p[0] for p in data], dtype=float)
    y = np.array([p[1] for p in data], dtype=float)
    slope = float(np.polyfit(t, y, 1)[0]) * 60
    now = float(y[-5:].mean())
    if now >= crit_t:
        return slope, f'Already at the critical level ({crit_t:.0f} C). Stop or unload the motor.'
    if slope > 0.5:
        mins = (crit_t - now) / slope
        return slope, (f'Rising about {slope:.1f} C per minute. At this rate it reaches '
                       f'{crit_t:.0f} C in about {mins:.0f} min.')
    if slope < -0.5:
        return slope, f'Falling about {abs(slope):.1f} C per minute. The situation is improving.'
    return slope, 'Temperature has been steady over the last seconds.'


def risk_level(confirmed, temp, warn_t, crit_t, slope):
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
    return ('<div class="metrics">'
            f'<div><span>Est. temperature</span><b>{temp:.0f} C</b></div>'
            f'<div><span>AI confidence</span><b>{conf:.0%}</b></div>'
            f'<div><span>Failure risk</span><b>{risk}</b></div>'
            '</div>')


def _items(tag, items):
    return f'<{tag}>' + ''.join(f'<li>{x}</li>' for x in items) + f'</{tag}>'


def panel_html(kind, sev, info, label, zone, conf, temp, risk, pred):
    """kind: 'normal' | 'checking' | 'alert'. Everything is one line: no blank lines."""
    pred_card = ('<div class="card"><h4>Future prediction</h4>'
                 f'<p>{pred}</p></div>')
    if kind == 'normal':
        return ('<div class="ok-box"><div class="alert-title">NORMAL</div>'
                '<div>No fault detected</div></div>'
                + _metrics(temp, conf, risk) + pred_card)
    if kind == 'checking':
        return ('<div class="warn-box"><div class="alert-title">CHECKING</div>'
                '<div>Possible problem seen. Confirming over the next frames...</div></div>'
                + _metrics(temp, conf, risk) + pred_card)
    return (
        f'<div class="alert-box sev-{sev.lower()}">'
        f'<div class="alert-title">{sev} ALERT</div><div>{info["title"]}</div></div>'
        + _metrics(temp, conf, risk)
        + '<div class="card"><h4>Faulty component</h4>'
          f'<p><b>{info["component"]}</b></p><p>Hot area: {zone}</p></div>'
        + '<div class="card"><h4>Likely causes</h4>' + _items('ul', info['causes']) + '</div>'
        + '<div class="card"><h4>What to do</h4>' + _items('ol', info['actions'])
        + f'<p class="safe">{SAFETY}</p></div>'
        + '<div class="card"><h4>Future prediction</h4>'
          f'<p>{pred}</p><p>{info["outlook"]}</p></div>')
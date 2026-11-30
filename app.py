import io
import math
import struct
import tempfile
import time
import wave
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from detector import FaultDetector, draw

st.set_page_config(page_title='Motor Fault Detection', layout='wide')
st.title('Thermal Motor Fault Detection')

st.markdown(
    '<style>'
    '.alert-box{background:#c62828;color:white;padding:18px;border-radius:10px;'
    'border:4px solid #ffeb3b;font-size:18px;animation:blink 0.8s infinite;}'
    '.alert-title{font-size:32px;font-weight:bold;margin-bottom:6px;}'
    '@keyframes blink{50%{opacity:0.55;}}'
    '</style>',
    unsafe_allow_html=True)

ALERT_HTML = (
    '<div class="alert-box">'
    '<div class="alert-title">FAULT ALERT</div>'
    '<div>Fault type: {label}</div>'
    '<div>Probable location: {zone}</div>'
    '<div>Estimated temperature: {temp:.0f} C</div>'
    '</div>')


def make_beep():
    rate = 22050
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        n = int(rate * 0.6)
        w.writeframes(b''.join(
            struct.pack('<h', int(12000 * math.sin(2 * math.pi * 880 * t / rate)))
            for t in range(n)))
    return buf.getvalue()


BEEP = make_beep()


@st.cache_resource
def load_detector():
    return FaultDetector()


det = load_detector()

if 'alerts' not in st.session_state:
    st.session_state.alerts = []

mode = st.sidebar.radio('Input', ['Upload image', 'Upload video', 'Live camera'])
tmin = st.sidebar.number_input('Colour scale: coolest temperature (C)', value=20)
tmax = st.sidebar.number_input('Colour scale: hottest temperature (C)', value=120)
streak_needed = st.sidebar.slider('Fault checks in a row before alert', 1, 15, 3)
cooldown = st.sidebar.slider('Seconds between logged alerts', 5, 120, 20)
beep_on = st.sidebar.checkbox('Beep on alert', value=True)
if st.sidebar.button('Clear alert log'):
    st.session_state.alerts = []

left, right = st.columns([3, 2])
view = left.empty()
banner = right.empty()
snap = right.empty()
sound = right.empty()
log_box = right.empty()


def show_log():
    if st.session_state.alerts:
        log_box.table(pd.DataFrame(st.session_state.alerts[-5:]))


show_log()


def process(frame, i, state):
    if i % 3 == 0 or 'r' not in state:
        r = det.analyze(frame, tmin, tmax)
        state['r'] = r
        state['streak'] = state.get('streak', 0) + 1 if r['fault'] else 0
    r = state['r']
    out = draw(frame, r)
    label, zone, temp = r['label'], r['zone'], r['temp']
    streak = state.get('streak', 0)
    if r['fault'] and streak >= streak_needed:
        banner.markdown(ALERT_HTML.format(label=label, zone=zone, temp=temp),
                        unsafe_allow_html=True)
        if time.time() - state.get('last_alert', 0) > cooldown:
            state['last_alert'] = time.time()
            st.session_state.alerts.append({
                'Time': datetime.now().strftime('%H:%M:%S'),
                'Fault': label,
                'Location': zone,
                'Temp (C)': round(temp)})
            snap.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB),
                       caption='Frame that triggered the alert')
            if beep_on:
                sound.audio(BEEP, format='audio/wav', autoplay=True)
            show_log()
    elif r['fault']:
        banner.warning('Possible fault, checking the next frames...')
    else:
        banner.success('Motor looks normal')
    view.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


if mode == 'Upload image':
    f = st.file_uploader('Thermal image', type=['jpg', 'jpeg', 'png', 'bmp'])
    if f:
        frame = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
        process(frame, 0, {'streak': streak_needed - 1})

elif mode == 'Upload video':
    f = st.file_uploader('Thermal video', type=['mp4', 'avi', 'mov'])
    if f:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tmp.write(f.read())
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        state, i = {}, 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            process(frame, i, state)
            i += 1
        cap.release()
        st.info('Video finished')

else:
    cam = st.sidebar.number_input('Camera number', value=0, step=1)
    run = st.checkbox('Start camera')
    if run:
        cap = cv2.VideoCapture(int(cam))
        state, i = {}, 0
        while run:
            ok, frame = cap.read()
            if not ok:
                st.warning('Cannot read from the camera')
                break
            process(frame, i, state)
            i += 1
        cap.release()
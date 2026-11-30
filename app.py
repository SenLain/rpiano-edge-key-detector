import json
import os
import uuid
import streamlit as st
import config

PIANO_MIDI_RANGES = {
    25: (48, 72),   # C3 - C5
    49: (36, 84),   # C2 - C6
    61: (36, 96),   # C2 - C7
    76: (28, 103),  # E1 - G7
    88: (21, 108),  # A0 - C8
}
BLACK_PITCH_CLASSES = {1, 3, 6, 8, 10}


def build_piano_svg(num_keys, active_midis):
    start_midi, end_midi = PIANO_MIDI_RANGES.get(num_keys, (21, 108))
    white_midis = [m for m in range(start_midi, end_midi + 1) if (m % 12) not in BLACK_PITCH_CLASSES]

    white_w, white_h = 24.0, 115.0
    black_w, black_h = 14.5, 72.0
    total_w = len(white_midis) * white_w

    svg_parts = [
        f'<svg viewBox="0 0 {total_w} {white_h}" preserveAspectRatio="xMidYMid meet" '
        f'style="display:block; width:100%; max-height:8.75rem; margin:0 auto; '
        f'border-radius:0.375rem; border:0.0625rem solid #334155; background:#0f172a;">'
    ]

    white_x_map = {}
    for idx, midi in enumerate(white_midis):
        x = idx * white_w
        white_x_map[midi] = x
        is_active = midi in active_midis
        fill = "#3b82f6" if is_active else "#f8fafc"
        svg_parts.append(
            f'<rect x="{x}" y="0" width="{white_w - 1}" height="{white_h}" '
            f'rx="2" fill="{fill}" stroke="#94a3b8" stroke-width="0.8"/>'
        )
        if midi % 12 == 0:
            octave = (midi // 12) - 1
            text_color = "#ffffff" if is_active else "#64748b"
            svg_parts.append(
                f'<text x="{x + white_w / 2}" y="{white_h - 8}" text-anchor="middle" '
                f'font-size="9" font-family="sans-serif" fill="{text_color}">C{octave}</text>'
            )

    for midi in range(start_midi, end_midi + 1):
        if (midi % 12) in BLACK_PITCH_CLASSES and (midi - 1) in white_x_map:
            x = white_x_map[midi - 1] + white_w - (black_w / 2.0)
            is_active = midi in active_midis
            fill = "#60a5fa" if is_active else "#1e293b"
            svg_parts.append(
                f'<rect x="{x}" y="0" width="{black_w}" height="{black_h}" '
                f'rx="2" fill="{fill}" stroke="#0f172a" stroke-width="1"/>'
            )

    svg_parts.append("</svg>")
    return "".join(svg_parts)

def send_command(payload):
    tmp_path = config.COMMAND_FILE.with_name(
        f"{config.COMMAND_FILE.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp_path, config.COMMAND_FILE)
    finally:
        tmp_path.unlink(missing_ok=True)

def read_live_state():
    if not config.STATE_FILE.exists():
        return None
    try:
        with open(config.STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def on_listening_change():
    send_command({"action": "set_listening", "value": st.session_state.listening_toggle})

def on_piano_size_change():
    send_command({"action": "set_piano_keys", "value": st.session_state.piano_size_select})

def on_conf_threshold_change():
    send_command({"action": "set_conf_threshold", "value": st.session_state.conf_slider})

def on_volume_gate_change():
    send_command({"action": "set_volume_gate", "value": st.session_state.volume_slider})

def render_sidebar(state):
    with st.sidebar:
        st.header("Piano & AI Settings")

        backend_keys = state["config"]["pianoKeys"]
        if st.session_state.get("last_backend_keys") != backend_keys:
            st.session_state.last_backend_keys = backend_keys
            st.session_state.piano_size_select = (
                backend_keys if backend_keys in config.STANDARD_PIANO_SIZES else 88
            )

        st.selectbox(
            "Visual Piano Layout (Keys)",
            options=config.STANDARD_PIANO_SIZES,
            key="piano_size_select",
            on_change=on_piano_size_change,
        )

        backend_conf = float(state["config"]["confThreshold"])
        if st.session_state.get("last_backend_conf") != backend_conf:
            st.session_state.last_backend_conf = backend_conf
            st.session_state.conf_slider = backend_conf

        st.slider(
            "Note Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            step=0.05,
            key="conf_slider",
            on_change=on_conf_threshold_change,
        )

        backend_gate = float(state["config"]["volumeGate"])
        if st.session_state.get("last_backend_gate") != backend_gate:
            st.session_state.last_backend_gate = backend_gate
            st.session_state.volume_slider = backend_gate

        st.slider(
            "Mic Volume Gate (RMS)",
            min_value=0.0030,
            max_value=0.0250,
            step=0.0005,
            format="%.4f",
            key="volume_slider",
            on_change=on_volume_gate_change,
        )

        with st.expander("Advanced Stats"):
            rms = state["rms"]
            st.progress(min(1.0, rms / 0.05), text=f"Mic RMS: {rms:.4f} (Gate: {backend_gate:.4f})")

            s1, s2 = st.columns(2)
            s1.metric("AI Latency", f"{state['latency_ms']:.2f} ms")
            s2.metric("IoT Hub", "Connected" if state["iot_connected"] else "Offline")

            st.caption(f"Audio Input: `{state['mic_info']}`")


def render_top_bar(state):
    is_listening = state["is_listening"]
    is_recording = state["recording"]

    if st.session_state.get("last_backend_listening") != is_listening:
        st.session_state.last_backend_listening = is_listening
        st.session_state.listening_toggle = is_listening

    if not is_listening:
        status_label = "PAUSED"
    elif is_recording:
        status_label = "RECORDING"
    else:
        status_label = "LIVE"

    c_toggle, c_start, c_stop, c_stat, c_notes = st.columns([1, 1.3, 1.3, 0.7, 0.3], vertical_alignment="center")
    with c_toggle:
        st.toggle("Mic AI Listening", key="listening_toggle", on_change=on_listening_change)
    with c_start:
        if st.button(
            "Start Recording",
            use_container_width=True,
            type="primary",
            disabled=(not is_listening) or is_recording,
        ):
            send_command({"action": "start"})
    with c_stop:
        if st.button(
            "Stop & Detect Key",
            use_container_width=True,
            disabled=(not is_listening) or (not is_recording),
        ):
            send_command({"action": "stop"})
    with c_stat:
        st.metric("Status", status_label)
    with c_notes:
        st.metric("Notes", state["recorded_notes_count"])


def render_live_piano(state):
    num_keys = state["config"]["pianoKeys"]
    detected = state.get("detected", [])
    recent_notes = state.get("recent_notes", [])

    start_midi, end_midi = PIANO_MIDI_RANGES.get(num_keys, (21, 108))
    active_midis = {item["midi"] for item in detected if "midi" in item}
    out_of_range = [
        item["note"] for item in detected
        if "midi" in item and not (start_midi <= item["midi"] <= end_midi)
    ]

    st.markdown(build_piano_svg(num_keys, active_midis), unsafe_allow_html=True)

    if out_of_range:
        st.caption(f"Detected outside {num_keys}-key visual range: `{'`, `'.join(out_of_range)}`")

    with st.expander("Recent Notes & Confidence", expanded=False):
        if detected:
            live_str = "  ·  ".join([f"**{d['note']}** ({d['conf']:.2f})" for d in detected])
            st.markdown(f"Active now: {live_str}")
        else:
            st.caption("Active now: None")

        if recent_notes:
            st.markdown(f"History: `{' → '.join(recent_notes)}`")
        else:
            st.caption("History: Play some notes to populate the chain.")

def render_key_result(result):
    if not result:
        return

    status = result.get("cloud_status")
    with st.container(border=True):
        st.subheader("Detected Musical Key")
        
        if status == "completed":
            st.success(f"🎹 **{result['predicted_key']}**")
        elif status == "waiting":
            st.info(f"⏳ {result['predicted_key']}")
        else:
            st.warning(f"⚠️ {result['predicted_key']}")

        st.caption(f"Session `{result['session_id']}` • Notes Played: `{result['notes_played']}` - Total: {result['total_notes']}")


@st.fragment(run_every=0.3)
def live_dashboard():
    state = read_live_state()
    if state is None:
        st.warning("Waiting for `main.py` to start...")
        return

    render_sidebar(state)
    render_top_bar(state)
    st.divider()
    render_live_piano(state)
    render_key_result(state.get("last_result"))


def main():
    st.set_page_config(page_title="RPIano", layout="wide")
    st.title("Edge AI Piano Note & Key Detector")
    live_dashboard()

if __name__ == "__main__":
    main()
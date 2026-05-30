"""SignBridge — CustomTkinter desktop interface.

A starter scaffold that wraps the recognition logic in `recognition.py` with a
windowed GUI: live video panel on the left, gesture/sentence readout and
controls on the right. The camera + MediaPipe work runs on a background thread
so the UI never freezes; the Tk main thread only renders the latest frame.

Run:  ./sign_bridge_venv/bin/python app.py
"""

import time
import threading
from collections import deque

import cv2
import customtkinter as ctk
from PIL import Image

import recognition as rec
from status_light import StatusLight


# ---------------------------------------------------------------------------
# Background camera + recognition worker
# ---------------------------------------------------------------------------
class RecognitionWorker(threading.Thread):
    """Reads the camera, runs MediaPipe + KNN, and exposes the latest state.

    The GUI polls `latest_frame` and `state` (both guarded by `lock`); the
    worker never touches Tk widgets directly — that keeps Tk single-threaded.
    """

    def __init__(self):
        super().__init__(daemon=True)
        self.camera_index = 0
        self._stop = threading.Event()
        self.lock = threading.Lock()

        self.latest_frame = None      # RGB numpy array for display
        self.frame_id = 0             # bumped on each new frame so the GUI can skip redraws
        self.state = {
            'gesture': None,
            'distance': None,
            'sentence': '',
            'spoken': None,
            'status': 'starting…',
        }

        self.db_features, self.db_labels = rec.load_gesture_db()
        self.auto_speak = True
        self._speak_request = threading.Event()
        self._clear_request = threading.Event()

    # --- public controls (called from the GUI thread) ---------------------
    def stop(self):
        self._stop.set()

    def request_speak(self):
        self._speak_request.set()

    def request_clear(self):
        self._clear_request.set()

    def snapshot(self):
        with self.lock:
            return self.frame_id, self.latest_frame, dict(self.state)

    # --- worker loop ------------------------------------------------------
    def run(self):
        hands = rec.make_hands()
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            with self.lock:
                self.state['status'] = f'Cannot open camera {self.camera_index}'
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, rec.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, rec.CAMERA_HEIGHT)

        light = StatusLight()  # Arduino NeoPixel over I2C (no-op if unavailable)

        history = deque(maxlen=rec.SMOOTHING_WINDOW)
        sentence_buffer = ''
        last_committed = None
        last_hand_time = time.time()

        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                continue
            h, w, _ = frame.shape
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Detection cost scales with pixel count, so run MediaPipe on a
            # downscaled copy. Landmarks come back normalized (0–1), so they
            # still map onto the full-res frame for drawing and feature use.
            if w > rec.PROCESS_WIDTH:
                s = rec.PROCESS_WIDTH / w
                detect_img = cv2.resize(frame_rgb, None, fx=s, fy=s,
                                        interpolation=cv2.INTER_AREA)
            else:
                detect_img = frame_rgb
            detect_img.flags.writeable = False  # lets MediaPipe skip a copy
            result = hands.process(detect_img)

            current_label, current_dist = None, None
            if result.multi_hand_landmarks:
                last_hand_time = time.time()
                for handslms in result.multi_hand_landmarks:
                    # Match save_gestures.py's convention exactly: it does
                    # `x, y, c = frame.shape` (x=height, y=width) then
                    # lmx = lm.x * x, lmy = lm.y * y. Mismatching this distorts
                    # the normalized aspect ratio and breaks every match.
                    points = [[int(lm.x * h), int(lm.y * w)] for lm in handslms.landmark]
                    rec.draw_landmarks(
                        frame_rgb, handslms, rec.HAND_CONNECTIONS,
                        rec.DrawingSpec(color=(3, 252, 244), thickness=2, circle_radius=2),
                        rec.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))
                    feature = rec.normalize_landmarks(points)
                    label, dist = rec.predict_gesture(feature, self.db_features, self.db_labels)
                    if current_label is None and current_dist is None:
                        current_label, current_dist = label, dist

            # temporal smoothing
            history.append(current_label)
            most_common, count = rec.Counter(history).most_common(1)[0]
            stable = most_common is not None and count >= (rec.SMOOTHING_WINDOW // 2 + 1)
            if stable and most_common != last_committed:
                if not sentence_buffer:
                    light.off()  # starting a fresh phrase — clear the last result
                sentence_buffer += str(most_common)
                last_committed = most_common

            # manual clear
            if self._clear_request.is_set():
                self._clear_request.clear()
                sentence_buffer, last_committed = '', None

            # manual or automatic speak
            manual_speak = self._speak_request.is_set()
            should_speak = manual_speak or (
                self.auto_speak and sentence_buffer
                and (time.time() - last_hand_time) > rec.PAUSE_SECONDS)
            spoken_text = None
            if should_speak:
                self._speak_request.clear()
                if sentence_buffer:
                    try:
                        words = rec.segment_text(sentence_buffer)
                        spoken_text = ' '.join(words) if words else sentence_buffer
                        rec.speak(spoken_text)
                        # Green only if the letters formed real words; otherwise red.
                        if rec.words_recognized(words):
                            light.success()
                        else:
                            light.failure()
                    except Exception as exc:
                        light.failure()  # TTS or segmentation error
                        spoken_text = None
                        print(f'[signbridge] phrase creation failed: {exc}')
                    sentence_buffer, last_committed = '', None
                elif manual_speak:
                    light.failure()  # asked to speak with nothing built yet

            if self.db_features is None:
                status = 'No gestures.csv — run save_gestures.py first'
            elif stable:
                status = 'Tracking'
            elif current_dist is not None:
                status = 'No match'
            else:
                status = 'Show your hand to the camera'

            with self.lock:
                self.latest_frame = frame_rgb
                self.frame_id += 1
                self.state.update(
                    gesture=most_common if stable else None,
                    distance=current_dist,
                    sentence=sentence_buffer,
                    spoken=spoken_text if spoken_text else self.state['spoken'],
                    status=status,
                )

        cap.release()
        light.close()


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class SignBridgeApp(ctk.CTk):
    REFRESH_MS = 33  # ~30 fps GUI poll; the camera rarely exceeds this on a Pi

    def __init__(self):
        super().__init__()
        self.title('SignBridge')
        self.geometry('1100x640')
        self.minsize(900, 560)

        ctk.set_appearance_mode('dark')
        ctk.set_default_color_theme('blue')

        self.worker = None
        self._last_frame_id = -1

        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_video_panel()
        self._build_control_panel()

        self.protocol('WM_DELETE_WINDOW', self._on_close)
        self.start_worker()
        self.after(self.REFRESH_MS, self._refresh)

    # --- layout -----------------------------------------------------------
    def _build_video_panel(self):
        self.video_frame = ctk.CTkFrame(self, corner_radius=12)
        self.video_frame.grid(row=0, column=0, padx=(16, 8), pady=16, sticky='nsew')
        self.video_label = ctk.CTkLabel(self.video_frame, text='Starting camera…')
        self.video_label.pack(expand=True, fill='both', padx=8, pady=8)

    def _build_control_panel(self):
        panel = ctk.CTkFrame(self, corner_radius=12)
        panel.grid(row=0, column=1, padx=(8, 16), pady=16, sticky='nsew')

        ctk.CTkLabel(panel, text='SignBridge',
                     font=ctk.CTkFont(size=24, weight='bold')).pack(pady=(18, 4))
        self.status_label = ctk.CTkLabel(panel, text='', text_color='#9aa0a6')
        self.status_label.pack(pady=(0, 16))

        ctk.CTkLabel(panel, text='GESTURE', font=ctk.CTkFont(size=12, weight='bold'),
                     text_color='#9aa0a6').pack()
        self.gesture_label = ctk.CTkLabel(panel, text='—',
                                          font=ctk.CTkFont(size=44, weight='bold'))
        self.gesture_label.pack(pady=(0, 4))
        self.distance_label = ctk.CTkLabel(panel, text='', text_color='#9aa0a6')
        self.distance_label.pack(pady=(0, 16))

        ctk.CTkLabel(panel, text='SENTENCE', font=ctk.CTkFont(size=12, weight='bold'),
                     text_color='#9aa0a6').pack()
        self.sentence_box = ctk.CTkTextbox(panel, height=70, wrap='word',
                                           font=ctk.CTkFont(size=18))
        self.sentence_box.pack(fill='x', padx=16, pady=(4, 8))
        self.sentence_box.configure(state='disabled')

        self.spoken_label = ctk.CTkLabel(panel, text='', text_color='#34a853',
                                         wraplength=240)
        self.spoken_label.pack(pady=(0, 16))

        ctk.CTkButton(panel, text='🔊  Speak now', command=self._on_speak).pack(
            fill='x', padx=16, pady=4)
        ctk.CTkButton(panel, text='🗑  Clear', fg_color='#5f6368',
                      hover_color='#80868b', command=self._on_clear).pack(
            fill='x', padx=16, pady=4)

        self.auto_speak_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(panel, text='Auto-speak after pause',
                      variable=self.auto_speak_var,
                      command=self._on_toggle_auto).pack(pady=(14, 16))

    # --- worker lifecycle -------------------------------------------------
    def start_worker(self):
        self.worker = RecognitionWorker()
        self.worker.auto_speak = self.auto_speak_var.get()
        self.worker.start()

    # --- callbacks --------------------------------------------------------
    def _on_speak(self):
        if self.worker:
            self.worker.request_speak()

    def _on_clear(self):
        if self.worker:
            self.worker.request_clear()

    def _on_toggle_auto(self):
        if self.worker:
            self.worker.auto_speak = self.auto_speak_var.get()

    def _on_close(self):
        if self.worker:
            self.worker.stop()
            self.worker.join(timeout=2)
        self.destroy()

    # --- render loop ------------------------------------------------------
    def _refresh(self):
        if self.worker:
            frame_id, frame, state = self.worker.snapshot()
            if frame is not None and frame_id != self._last_frame_id:
                self._last_frame_id = frame_id
                self._show_frame(frame)
            self.status_label.configure(text=state['status'])
            self.gesture_label.configure(text=state['gesture'] or '—')
            self.distance_label.configure(
                text=f"dist {state['distance']:.2f}" if state['distance'] is not None else '')
            self._set_sentence(state['sentence'] or '…')
            if state['spoken']:
                self.spoken_label.configure(text=f"🗣  “{state['spoken']}”")
        self.after(self.REFRESH_MS, self._refresh)

    def _show_frame(self, frame_rgb):
        panel_w = max(self.video_frame.winfo_width() - 16, 160)
        panel_h = max(self.video_frame.winfo_height() - 16, 120)
        h, w, _ = frame_rgb.shape
        scale = min(panel_w / w, panel_h / h)
        size = (int(w * scale), int(h * scale))
        img = Image.fromarray(frame_rgb)
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=size)
        self.video_label.configure(image=ctk_img, text='')
        self.video_label.image = ctk_img  # keep a reference

    def _set_sentence(self, text):
        self.sentence_box.configure(state='normal')
        self.sentence_box.delete('1.0', 'end')
        self.sentence_box.insert('1.0', text)
        self.sentence_box.configure(state='disabled')


if __name__ == '__main__':
    SignBridgeApp().mainloop()

"""
Sign Language Recognition (Characters) - main application with a graphical interface.

    python app.py

Features: live webcam recognition, image upload, video-file upload, predicted
letter, confidence score, view of the segmented hand (the CNN input),
start / stop and clear / reset buttons, and on-screen instructions.
"""
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import config
from utils.predictor import ModelNotFoundError, PredictionSmoother, SignPredictor
from utils.preprocessing import get_roi_box, imread_unicode, preprocess_roi

# ---- colours ---------------------------------------------------------------
BG = "#eef1f7"
HEADER = "#1f2a44"
CARD = "#ffffff"
ACCENT = "#2f6fed"
GOOD = "#1a9b55"
WARN = "#d9822b"
TEXT = "#1d2433"
MUTED = "#6b7385"

VIEW_W, VIEW_H = 640, 480
PROC_SIZE = 200

INSTRUCTIONS = (
    "1.  Click  START WEBCAM  and allow camera access.\n"
    "2.  Show ONE hand inside the BLUE square. Use a plain, well-lit background.\n"
    "3.  Hold the sign steady for about a second. The letter and confidence appear on the right.\n"
    "4.  The small black-and-white picture is what the neural network sees. "
    "If your hand does not look like a clean black shape, change the light or background.\n"
    "5.  You can also use  UPLOAD IMAGE  or  UPLOAD VIDEO.  "
    "For images, use a close-up photo of one hand on a plain background.\n"
    "6.  CLEAR / RESET  empties the result.   STOP  switches the camera off."
)


def fit_image(image_bgr, max_w, max_h):
    height, width = image_bgr.shape[:2]
    scale = min(max_w / width, max_h / height)
    new_size = (max(int(width * scale), 1), max(int(height * scale), 1))
    return cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)


def to_photo(image):
    """OpenCV image (BGR or gray) -> Tk PhotoImage."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


class SignLanguageApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sign Language Recognition (Characters)")
        self.configure(bg=BG)
        self.minsize(1080, 760)

        self.predictor = None
        self.smoother = PredictionSmoother()
        self.capture = None
        self.mode = "idle"          # "idle", "webcam" or "video"
        self.after_id = None
        self.frame_no = 0
        self._photo_main = None
        self._photo_proc = None
        self._load_result = None    # filled by the loader thread
        self._load_done = False
        self._video_delay = 15

        self._build_style()
        self._build_ui()
        self._show_placeholders()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.set_status("Loading the trained model ...", MUTED)
        threading.Thread(target=self._load_model_worker, daemon=True).start()
        self.after(200, self._poll_model_loading)

    # ------------------------------------------------------------------ UI
    def _build_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Conf.Horizontal.TProgressbar", troughcolor="#dfe4ee",
                        background=ACCENT, thickness=18)

    def _button(self, parent, text, command, color=ACCENT):
        return tk.Button(parent, text=text, command=command, bg=color, fg="white",
                         activebackground=color, activeforeground="white",
                         disabledforeground="#c9cfdb", relief="flat", bd=0,
                         font=("Segoe UI", 10, "bold"), padx=14, pady=9, cursor="hand2")

    def _build_ui(self):
        header = tk.Frame(self, bg=HEADER)
        header.pack(fill="x")
        tk.Label(header, text="Sign Language Recognition (Characters)", bg=HEADER, fg="white",
                 font=("Segoe UI", 20, "bold")).pack(anchor="w", padx=24, pady=(14, 0))
        tk.Label(header, text="American Sign Language fingerspelling  |  CNN  |  "
                              "TensorFlow / Keras  |  OpenCV",
                 bg=HEADER, fg="#b9c3dc", font=("Segoe UI", 10)).pack(anchor="w", padx=24, pady=(0, 14))

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=14)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)

        # ---- left: input view
        left = tk.Frame(body, bg=CARD, highlightbackground="#d7dce8", highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        tk.Label(left, text="Camera / Input", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=14, pady=(10, 4))
        self.main_canvas = tk.Canvas(left, width=VIEW_W, height=VIEW_H, bg="#10131c",
                                     highlightthickness=0)
        self.main_canvas.pack(padx=14, pady=(0, 10))

        controls = tk.Frame(left, bg=CARD)
        controls.pack(fill="x", padx=14, pady=(0, 14))
        self.btn_start = self._button(controls, "START WEBCAM", self.start_webcam, GOOD)
        self.btn_stop = self._button(controls, "STOP", self.stop, "#c0392b")
        self.btn_image = self._button(controls, "UPLOAD IMAGE", self.upload_image)
        self.btn_video = self._button(controls, "UPLOAD VIDEO", self.upload_video)
        self.btn_clear = self._button(controls, "CLEAR / RESET", self.reset, "#59627a")
        for button in (self.btn_start, self.btn_stop, self.btn_image, self.btn_video, self.btn_clear):
            button.pack(side="left", padx=(0, 8))
        self.btn_stop.config(state="disabled")

        # ---- right: results
        right = tk.Frame(body, bg=CARD, highlightbackground="#d7dce8", highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew")
        tk.Label(right, text="Predicted sign", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=14, pady=(10, 0))
        self.sign_var = tk.StringVar(value="-")
        tk.Label(right, textvariable=self.sign_var, bg=CARD, fg=ACCENT,
                 font=("Segoe UI", 88, "bold")).pack(pady=(0, 0))

        self.conf_var = tk.StringVar(value="Confidence: -")
        tk.Label(right, textvariable=self.conf_var, bg=CARD, fg=TEXT,
                 font=("Segoe UI", 13)).pack()
        self.conf_bar = ttk.Progressbar(right, style="Conf.Horizontal.TProgressbar",
                                        length=280, maximum=100)
        self.conf_bar.pack(pady=(6, 4))
        self.top_var = tk.StringVar(value="")
        tk.Label(right, textvariable=self.top_var, bg=CARD, fg=MUTED,
                 font=("Segoe UI", 10)).pack()

        tk.Label(right, text="Segmented hand (CNN input)", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=14, pady=(14, 4))
        self.proc_canvas = tk.Canvas(right, width=PROC_SIZE, height=PROC_SIZE, bg="#ffffff",
                                     highlightthickness=1, highlightbackground="#d7dce8")
        self.proc_canvas.pack(pady=(0, 10))

        # ---- bottom: instructions + status
        bottom = tk.Frame(self, bg=BG)
        bottom.pack(fill="x", padx=20, pady=(0, 10))
        box = tk.Frame(bottom, bg=CARD, highlightbackground="#d7dce8", highlightthickness=1)
        box.pack(fill="x")
        tk.Label(box, text="How to use", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=14, pady=(8, 0))
        tk.Label(box, text=INSTRUCTIONS, bg=CARD, fg=TEXT, justify="left", wraplength=1020,
                 font=("Segoe UI", 10)).pack(anchor="w", padx=14, pady=(2, 10))
        self.status_var = tk.StringVar()
        self.status_label = tk.Label(self, textvariable=self.status_var, bg="#dfe4ee",
                                     fg=TEXT, anchor="w", font=("Segoe UI", 10), padx=14, pady=5)
        self.status_label.pack(fill="x", side="bottom")

    # -------------------------------------------------------------- helpers
    def set_status(self, text, color=TEXT):
        self.status_var.set(text)
        self.status_label.config(fg=color)

    def _show_placeholders(self):
        self.main_canvas.delete("all")
        self.main_canvas.create_text(VIEW_W // 2, VIEW_H // 2, fill="#8d96ad",
                                     font=("Segoe UI", 14), justify="center",
                                     text="Camera feed or uploaded image\nwill appear here")
        self.proc_canvas.delete("all")
        self.proc_canvas.create_text(PROC_SIZE // 2, PROC_SIZE // 2, fill="#9aa2b6",
                                     font=("Segoe UI", 10), text="no image yet")
        self._photo_main = None
        self._photo_proc = None

    def _draw_main(self, image_bgr):
        fitted = fit_image(image_bgr, VIEW_W, VIEW_H)
        self._photo_main = to_photo(fitted)
        self.main_canvas.delete("all")
        self.main_canvas.create_image(VIEW_W // 2, VIEW_H // 2, image=self._photo_main)

    def _draw_processed(self, binary):
        big = cv2.resize(binary, (PROC_SIZE, PROC_SIZE), interpolation=cv2.INTER_NEAREST)
        self._photo_proc = to_photo(big)
        self.proc_canvas.delete("all")
        self.proc_canvas.create_image(PROC_SIZE // 2, PROC_SIZE // 2, image=self._photo_proc)

    def _show_result(self, sign, confidence, top3=None, color=ACCENT, note=""):
        self.sign_var.set(sign)
        self.conf_bar["value"] = 0 if confidence is None else confidence * 100
        self.conf_var.set("Confidence: -" if confidence is None
                          else f"Confidence: {confidence * 100:.1f}%")
        top_text = ""
        if top3:
            top_text = "Top 3:  " + "   ".join(f"{l} {c * 100:.0f}%" for l, c in top3)
        if note:
            top_text = (top_text + "\n" if top_text else "") + note
        self.top_var.set(top_text)

    def _set_running_buttons(self, running):
        self.btn_start.config(state="disabled" if running else "normal")
        self.btn_stop.config(state="normal" if running else "disabled")

    # ---------------------------------------------------------- model loading
    def _load_model_worker(self):
        try:
            self._load_result = ("ok", SignPredictor())
        except ModelNotFoundError as exc:
            self._load_result = ("missing", str(exc))
        except Exception as exc:  # any other problem (corrupt file, TensorFlow error ...)
            self._load_result = ("error", f"{type(exc).__name__}: {exc}")
        self._load_done = True

    def _poll_model_loading(self):
        if not self._load_done:
            self.after(200, self._poll_model_loading)
            return
        kind, value = self._load_result
        if kind == "ok":
            self.predictor = value
            self.set_status(f"Model ready  ({len(value.labels)} signs: "
                            f"{value.labels[0]} ... {value.labels[-1]}).  Click START WEBCAM.", GOOD)
        elif kind == "missing":
            self.set_status("No trained model yet. Close this window and run:  python train_model.py"
                            "   (the camera preview still works).", WARN)
        else:
            self.set_status("Could not load the model: " + value, "#c0392b")

    # ----------------------------------------------------------- video source
    def _open_capture(self, source):
        if isinstance(source, int) and sys.platform.startswith("win"):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        return cap

    def _begin_stream(self, source, mode):
        self.stop(quiet=True)
        cap = self._open_capture(source)
        if not cap.isOpened():
            cap.release()
            if mode == "webcam":
                messagebox.showerror(
                    "Camera error",
                    "Could not open the webcam.\n\n"
                    "- Close other apps that use the camera (Zoom, Teams, Camera app).\n"
                    "- Windows Settings > Privacy & security > Camera: allow desktop apps.\n"
                    "- Try CAMERA_INDEX = 1 in config.py.")
            else:
                messagebox.showerror("Video error", "Could not open this video file.")
            return
        self.capture = cap
        self.mode = mode
        self.frame_no = 0
        self.smoother.reset()
        self._video_delay = 15
        if mode == "video":
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            self._video_delay = int(min(max(1000 / fps - 10, 1), 100))
        self._set_running_buttons(True)
        self.set_status("Webcam running - keep one hand inside the blue square." if mode == "webcam"
                        else "Playing video - the hand must be inside the blue square.", GOOD)
        self._tick()

    def start_webcam(self):
        self._begin_stream(config.CAMERA_INDEX, "webcam")

    def upload_video(self):
        path = filedialog.askopenfilename(
            title="Choose a video", filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                                               ("All files", "*.*")])
        if path:
            self._begin_stream(path, "video")

    def _tick(self):
        if self.mode == "idle" or self.capture is None:
            return
        ok, frame = self.capture.read()
        if not ok:
            if self.mode == "video":
                self.stop(quiet=True)
                self.set_status("Video finished.", MUTED)
            else:
                self.stop(quiet=True)
                messagebox.showerror("Camera error", "The camera stopped sending images.")
                self.set_status("Camera stopped.", "#c0392b")
            return

        if self.mode == "webcam":
            frame = cv2.flip(frame, 1)
        x1, y1, x2, y2 = get_roi_box(frame.shape)
        binary = preprocess_roi(frame[y1:y2, x1:x2])
        self.frame_no += 1

        if self.predictor is not None and self.frame_no % config.PREDICT_EVERY_N_FRAMES == 0:
            pred = self.predictor.predict_binary(binary)
            label, confidence = self.smoother.update(pred.label, pred.confidence)
            if label is None:
                self._show_result("?", pred.confidence, pred.top_k(3),
                                  note="Uncertain - hold the sign steady inside the square")
            else:
                self._show_result(label, confidence, pred.top_k(3))

        cv2.rectangle(frame, (x1, y1), (x2, y2), config.ROI_COLOR_BGR, 2)
        self._draw_main(frame)
        self._draw_processed(binary)
        self.after_id = self.after(self._video_delay, self._tick)

    # ------------------------------------------------------------ image input
    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Choose an image of a hand sign",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if not path:
            return
        image = imread_unicode(path)
        if image is None:
            messagebox.showerror("Image error", "This image could not be read.")
            return
        self.stop(quiet=True)
        self.smoother.reset()
        self._draw_main(image)
        if self.predictor is None:
            self._show_result("-", None, note="No trained model loaded.")
            self.set_status("Run python train_model.py first, then restart the app.", WARN)
            return
        pred = self.predictor.predict_image(image)
        self._draw_processed(pred.processed)
        note = ""
        if pred.confidence < config.CONFIDENCE_THRESHOLD:
            note = "Low confidence - use a clear close-up of one hand on a plain background"
        self._show_result(pred.label, pred.confidence, pred.top_k(3), note=note)
        self.set_status(f"Image analysed: {path}", TEXT)

    # --------------------------------------------------------------- controls
    def stop(self, quiet=False):
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.mode = "idle"
        self._set_running_buttons(False)
        if not quiet:
            self.set_status("Stopped.", MUTED)

    def reset(self):
        self.smoother.reset()
        self._show_result("-", None)
        if self.mode == "idle":
            self._show_placeholders()
        self.set_status("Cleared." if self.mode == "idle" else "Result cleared - still running.", MUTED)

    def on_close(self):
        self.stop(quiet=True)
        self.destroy()


def main():
    app = SignLanguageApp()
    app.mainloop()


if __name__ == "__main__":
    main()


# Sign Language Recognition (Characters)

A vision-based system that recognises **American Sign Language (ASL) fingerspelling letters (A–Z)** from a webcam,
an uploaded image or a video file, using a **Convolutional Neural Network (CNN)** built with
**TensorFlow / Keras** and **OpenCV**. It follows the project report: capture video → pre-processing →
segmentation of the hand → feature extraction (CNN) → classification → display the predicted letter.

> **Honest note about accuracy.** This project does **not** ship a pre-trained model and does **not** claim any
> accuracy. You train it on your own images; `python train_model.py` and `python evaluate.py` then *measure* the
> real accuracy on your test images. Quote only those measured numbers.

---

## 1. What is in this folder

```
sign_language_recognition/
├── app.py                  <- MAIN APPLICATION (GUI): webcam / image / video recognition
├── capture_data.py         <- record your own dataset with the webcam (blue square ROI)
├── prepare_dataset.py      <- OR convert a downloaded image dataset into this format
├── train_model.py          <- train the CNN, then evaluate on data/test
├── evaluate.py             <- measure accuracy, confusion matrix, per-letter scores
├── predict.py              <- command-line prediction (image / video / webcam)
├── check_environment.py    <- checks Python, libraries, camera
├── config.py               <- all settings (folders, image size, camera number ...)
├── requirements.txt        <- exact library versions
├── utils/
│   ├── preprocessing.py    <- grayscale, blur, Otsu threshold, hand segmentation
│   ├── dataset.py          <- dataset checks and loading
│   ├── model_builder.py    <- the CNN architecture
│   ├── predictor.py        <- loads the model, predicts, smooths live predictions
│   └── evaluation.py       <- confusion matrix, precision/recall/F1, graphs
├── tests/                  <- automatic tests (unit tests + TensorFlow smoke test)
├── data/train/  data/test/ <- your dataset goes here (one sub-folder per letter)
├── models/                 <- the trained model is saved here
├── outputs/                <- graphs and reports are saved here
└── docs/                   <- requirements checklist, example image
```

### How the report's blocks map to the code

| Report block (Fig 3.1.2 / 3.1.1) | File / function |
|---|---|
| Image acquisition / Video acquisition | `app.py`, `predict.py`, `capture_data.py` (OpenCV `VideoCapture`, image/video upload) |
| Pre-processing | `utils/preprocessing.py` → `preprocess_roi()` (crop, resize, grayscale, Gaussian blur) |
| Segmentation → hand region | `utils/preprocessing.py` → `segment_hand()` (Otsu threshold, black hand on white, noise removal) |
| Feature extraction + Classification | `utils/model_builder.py` → CNN: Conv+ReLU → MaxPool → Flatten → Dense → Softmax |
| Training phase | `train_model.py` |
| Dataset ("database") | `data/train`, `data/test`, built with `capture_data.py` |
| Display results | `app.py` (letter + confidence), `predict.py` |

---

## 2. Step-by-step setup on Windows (PowerShell + VS Code)

### Step 1 – Install the right Python (one time)

TensorFlow 2.15 works with **Python 3.9, 3.10 or 3.11 (64-bit)**. It does **not** work with Python 3.12 or 3.13.
**Use Python 3.10.**

1. Download "Windows installer (64-bit)" for Python 3.10 from <https://www.python.org/downloads/windows/>.
2. In the installer **tick "Add python.exe to PATH"**, choose *Customize installation* and keep **"tcl/tk and IDLE"**
   ticked (the app window needs it).
3. Open PowerShell and check:
   ```powershell
   py -3.10 --version
   ```
   You should see `Python 3.10.x`.

Also install **Microsoft Visual C++ Redistributable 2015-2022 (x64)** if you have never installed it
(TensorFlow needs it): <https://aka.ms/vs/17/release/vc_redist.x64.exe>

### Step 2 – Extract the ZIP and open it in VS Code

1. Right-click `sign_language_recognition.zip` → **Extract All…** (e.g. to `C:\Projects`).
2. Open **VS Code** → **File → Open Folder…** → choose the extracted `sign_language_recognition` folder
   (the one that contains `app.py`).
3. Open a terminal inside VS Code: **Terminal → New Terminal**. Make sure it says **PowerShell**.

### Step 3 – Create and activate a virtual environment

Run these one at a time in the VS Code terminal:

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
```

You should now see `(venv)` at the start of the line.

If PowerShell says *"running scripts is disabled on this system"*, run this once and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Tell VS Code to use it: press **Ctrl+Shift+P** → type **Python: Select Interpreter** → pick the one that shows `.\venv\Scripts\python.exe`.

### Step 4 – Install the libraries

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This downloads about 500 MB (mostly TensorFlow) and can take several minutes.

### Step 5 – Check everything is installed

```powershell
python check_environment.py
python -m unittest discover -s tests
python tests/smoke_test_tensorflow.py
```

* `check_environment.py` lists every library, tkinter, and whether the camera opens.
* The unit tests should end with `OK`.
* The smoke test trains a tiny model on 3 drawn shapes and ends with **`SMOKE TEST PASSED`**.
  It proves TensorFlow, training, saving and prediction work on *your* computer (it takes about a minute). It does not use your real data.

---

## 3. Build the dataset

The report creates its **own dataset with OpenCV** (about **800 training and 200 testing images per sign**) because
a suitable raw-image dataset was not available. You have two options.

### Option A – Record your own images with the webcam (recommended, matches the report)

```powershell
python capture_data.py
```

A window opens with a **blue square**. A second small window shows the black-and-white image that is saved.

| Key | What it does |
|---|---|
| `A` … `Z` | choose the letter you are about to show |
| `1` / `2` | save into the **train** set / the **test** set |
| `SPACE` | save one image |
| `ENTER` | start/stop **auto-capture** (about 8 images per second) |
| `ESC` | quit |

How to do it:

1. Sit in front of a **plain, light wall or sheet**, with good light on your hand.
2. Press `A`, make the sign for A inside the blue square, press `ENTER`, and **slowly move/tilt your hand a little**
   (closer, further, slightly rotated) for a few seconds, press `ENTER` again to stop.
3. Repeat for every letter. Aim for **as many images as you can – the report used about 800 per letter for training**.
   For a first quick experiment 150–300 per letter is enough to see it working.
4. Press `2` and record **test images** (about 200 per letter in the report). For an honest accuracy figure, record the test images in a
   **different session** (different time, light, slightly different position) from the training images.

Images are saved as `data/train/A/A_00001.png`, `data/test/A/A_00001.png`, and so on.

> **J and Z** are normally signed with a *movement*. A single still image cannot capture that, so expect these two
> letters to be recognised less reliably. The report's folder listing contains all 26 letters, so all 26 are enabled.
> To exclude them, edit `CLASSES` in `config.py`.

### Option B – Convert an image dataset you downloaded

If you download an ASL alphabet image dataset (for example, the "ASL Alphabet" image dataset on Kaggle, which has
one sub-folder per letter), convert it like this:

```powershell
python prepare_dataset.py --source "C:\Users\YourName\Downloads\asl_alphabet_train" --max-per-class 1000
```

It converts each image into the same black-and-white format and splits it 80 % / 20 % into `data/train` and `data/test`.

Important limits (please read):
* Folders must be named by letter (`A`, `B`, …). Folders with other names (`del`, `space`, `nothing`) are skipped.
* I could not download or test any external dataset while writing this project, so check the folder layout yourself.
* Photos with **busy backgrounds** do not segment well with the simple threshold used here (the report's own listed
  weakness is sensitivity to lighting). A model trained on such photos may work poorly on *your* webcam. The best
  results come from recording your own images against a plain background (Option A) – or a mix of both.

---

## 4. Train the model

```powershell
python train_model.py
```

* It uses 85 % of `data/train` for learning and 15 % to watch for over-fitting (early stopping).
* At the end it **evaluates on `data/test`**, prints precision/recall/F1 per letter and the overall accuracy, and saves:
  * `models/sign_cnn.keras` and `models/labels.json`
  * `outputs/training_curves.png`, `outputs/confusion_matrix.png`, `outputs/classification_report.txt`, `outputs/metrics.json`
* Training on a normal laptop CPU takes from a few minutes to some tens of minutes depending on dataset size.

Measure accuracy again at any time (for example after adding more test images):

```powershell
python evaluate.py
```

**No pre-trained model is included.** I do not have your hand images, and inventing a model or accuracy number would
be dishonest. Training takes only the steps above.

---

## 5. Run the application

```powershell
python app.py
```

1. Wait until the bottom bar says **"Model ready"**.
2. Click **START WEBCAM**, show a sign inside the **blue square**, hold it steady for about a second.
3. The big letter and the **confidence** bar update on the right. The small black-and-white picture is the segmented hand that the CNN sees.
4. **UPLOAD IMAGE** / **UPLOAD VIDEO** test a saved picture or clip. **STOP** switches the camera off.
   **CLEAR / RESET** empties the result.

Command-line alternatives (no window layout, handy for quick tests):

```powershell
python predict.py --webcam
python predict.py --image "C:\path\to\hand.png"
python predict.py --video "C:\path\to\clip.mp4"
```

### Tips for good recognition
* Same set-up as when you recorded the training images: plain background, similar light, hand inside the blue square.
* If the small black-and-white picture does not show a clean black hand, the model cannot recognise it – change light/background.
* "Uncertain" means the network was not confident enough (threshold `CONFIDENCE_THRESHOLD` in `config.py`).
* The network always picks one of the trained letters, even for an empty square; confidence is not a guarantee of correctness.

---

## 6. Expected output (EXAMPLES – illustrative, not results from a real run)

`docs/preprocessing_example.png` was generated by this project's own preprocessing code from a **synthetic drawing**
of a hand (not a photo): left = input, right = binary result.

The following is an **example of the layout** of the training output. **The numbers are placeholders, not real results**;
your own run will print different values.

```
=== TEST SET RESULTS (images in data/test) ===
   class  precision   recall  f1-score  images
----------------------------------------------
       A        x.xxx    x.xxx     x.xxx     ...
       B        x.xxx    x.xxx     x.xxx     ...
       ...
Overall accuracy : xx.xx%  (N correct out of M test images)
```

---

## 7. Troubleshooting

| Problem | What to do |
|---|---|
| `py` is not recognised | Re-install Python and tick **Add python.exe to PATH**, or use the *Python Launcher* option. Close and re-open VS Code. |
| `py -3.10` says "No suitable Python runtime found" | Python 3.10 is not installed. Install it (Step 1). It can live next to other versions. |
| Activation blocked by "running scripts is disabled" | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` then activate again. |
| `ERROR: No matching distribution found for tensorflow==2.15.1` | You are using Python 3.12/3.13 or 32-bit Python. Re-create the venv with `py -3.10 -m venv venv`. |
| `DLL load failed` / `ImportError: ... _pywrap_tensorflow` | Install the Microsoft Visual C++ Redistributable (link in Step 1) and restart the PC. |
| `No module named 'tkinter'` | Re-run the Python installer → Modify → tick **tcl/tk and IDLE**. Re-create the venv. |
| `No module named 'cv2'` (or others) | The venv is not active (no `(venv)` shown) or install failed. Activate and run `pip install -r requirements.txt` again. |
| Camera does not open | Close Zoom/Teams/Camera app; Windows **Settings → Privacy & security → Camera** → allow desktop apps; set `CAMERA_INDEX = 1` in `config.py`. |
| `No training images found` | Create the dataset first (Section 3). Images must be in `data/train/A`, `data/train/B`, … |
| `These classes have fewer than 20 images` | Record more images for those letters, or remove those letter folders. |
| `The test folder must contain exactly the same classes…` | Record test images for the same letters as in training (or delete the extra folders). |
| `No trained model found` | Run `python train_model.py` first. |
| Model has N outputs but labels.json lists M | You changed the letters after training. Run `python train_model.py` again. |
| Predictions are poor | More and more varied images, plain background, good light, test in the same conditions, keep the hand fully inside the square, check the black-and-white preview. |
| Training is slow | Normal on CPU. Use fewer images for experiments or lower `EPOCHS` in `config.py`. |
| Messages like "oneDNN custom operations are on" | Harmless information from TensorFlow; already reduced by `config.py`. |

---

## 8. Reference: versions used

| Library | Version | Why |
|---|---|---|
| Python | 3.10 (64-bit) | supported by TensorFlow 2.15 on Windows |
| tensorflow | 2.15.1 | CNN training / inference (includes Keras) |
| numpy | 1.26.4 | TensorFlow 2.15 needs NumPy below 2.0 |
| opencv-python | 4.10.0.84 | camera, image processing |
| Pillow | 10.4.0 | shows images in the Tkinter window |
| matplotlib | 3.8.4 | confusion matrix and training graphs |
| tkinter | comes with Python | the application window |

## 9. What was and was not tested

See `docs/REQUIREMENTS_CHECKLIST.md` for the full comparison with the report, including the exact list of what has
been executed and what has not.

---

## 10. Browser version (recommended)

```powershell
.\venv\Scripts\python web_app.py      # then open http://localhost:5000
```

Recognition runs in the browser: MediaPipe finds 21 hand points and a small neural network (`models/landmark_model.json`)
names the letter. It does not use TensorFlow or the CNN above. To retrain and re-measure it: `python train_landmarks.py`
(results go to `outputs/landmark_report.txt`).

Training data (`data/landmarks/asl_landmarks.npz`): hand points from the Hugging Face datasets
`sid220/asl-now-fingerspelling` (MIT licence) and `Marxulia/asl_sign_languages_alphabets_v03` (no licence stated).


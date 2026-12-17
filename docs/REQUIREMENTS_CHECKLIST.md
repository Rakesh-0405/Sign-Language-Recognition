# Comparison with the project report

Source: *Sign Language Recognition (Characters)* – MVSR Engineering College mini-project report 2021-22.

## A. Requirements taken from the report

| # | Requirement in the report | Status | Where |
|---|---|---|---|
| 1 | Character (fingerspelling) recognition of ASL | Done | whole project, letters A–Z in `config.py` |
| 2 | Image acquisition **and** video acquisition (Fig 3.1.2) | Done | webcam, image upload, video upload in `app.py`; `predict.py` |
| 3 | Pre-processing | Done | `utils/preprocessing.py` |
| 4 | Segmentation → hand region (black hand on white, like the report's "after processing" picture) | Done (simple Otsu threshold) | `segment_hand()` |
| 5 | Feature extraction + classification with a CNN: convolution, ReLU, max pooling, flattening, full connection, softmax | Done | `utils/model_builder.py` |
| 6 | Own dataset created with OpenCV, ROI blue square on the webcam frame | Done | `capture_data.py` |
| 7 | Train / test split of about 800 / 200 images per sign | Supported (separate `data/train`, `data/test`) – **you must record the images** | `capture_data.py`, `prepare_dataset.py` |
| 8 | Training phase | Done | `train_model.py` |
| 9 | Recognition in real time from webcam video | Done | `app.py`, `predict.py --webcam` |
| 10 | Result displayed as text label of the letter | Done (plus confidence) | `app.py` |
| 11 | TensorFlow, Keras, OpenCV, Python, VS Code, Windows, webcam | Done | `requirements.txt`, README |
| 12 | Use-case flow: start webcam → capture video → gesture → extract features → match → display | Done | `app.py` |

## B. Items in the report that are **not** implemented or need attention

| Item | Notes |
|---|---|
| Objective "convert sign language into text **or voice**" | Text only. Speech output (e.g. `pyttsx3`) was left out to avoid an extra dependency. Can be added. |
| "Training accessibility only for the owner (authentication)" (Chapter 4.3) | Not implemented. Training/capture are separate command-line scripts that only the person with the project folder can run; there is no login. |
| Report's 95.8 % accuracy | **Not reproduced and not claimed.** Your accuracy must be measured with `python evaluate.py` on your own test images. If your measured number is different, report the measured one. |
| About 800 + 200 images × 26 letters | Not included (no dataset was provided). Must be recorded or converted by you. |
| J and Z (motion letters) | Included as static classes like in the report's folder listing; expect weaker results. |
| Word/sentence-level recognition | Report lists this as *future scope*; not implemented. |
| Report text inconsistencies (you may want to fix in your document) | Python "3.6+" is not compatible with TensorFlow 2.15 (use 3.9–3.11); the "Fig-4.1 / 4.2.x / 5.2.1" figure numbers do not match the 3.x chapter numbers; the certificate roll number for the third member (2451-18-737-159) differs from the cover page (2451-19-737-156); "PyCharm" appears in the VS Code installation steps. |
| Report text vs. code | The report's screenshots show model files named `model-bw.json/.h5` and the digits "ONE…NINE" in an older capture tool; this project uses a single `.keras` file and letters A–Z. |

## C. What was actually executed while building this project

Environment used for testing: Linux sandbox, Python 3.12, NumPy, OpenCV, Pillow, Matplotlib. **No TensorFlow, no Tkinter display and no webcam were available there.**

| Item | Result |
|---|---|
| Syntax check (`py_compile`) of every `.py` file | Passed |
| 21 unit tests (`python -m unittest discover -s tests`): preprocessing, polarity, noise removal, ROI box, Unicode paths, dataset counting/validation, dataset preparation, confusion matrix/precision/recall/F1, plot files, predictor with a stub model, smoothing | **Passed** |
| `prepare_dataset.py` CLI run on synthetic images | Passed |
| `predict.py`, `evaluate.py`, `train_model.py` friendly error messages (no model / no data) | Passed |
| `check_environment.py` | Ran; correctly reported what the sandbox lacked |

**Not executed (could not be run in the sandbox) – please run these on your PC:**

| Item | How you check it |
|---|---|
| CNN building, training, saving, loading with TensorFlow 2.15.1 | `python tests/smoke_test_tensorflow.py` → must print `SMOKE TEST PASSED` |
| Installing `requirements.txt` on Windows | `pip install -r requirements.txt` (versions were chosen from known TensorFlow 2.15 requirements, not installed here) |
| Tkinter GUI (`app.py`) | `python app.py` |
| Webcam capture, live recognition (`capture_data.py`, `app.py`, `predict.py --webcam`) | run them |
| Accuracy on real hand signs | `python train_model.py` / `python evaluate.py` after recording data |

If any of these fail on your PC, copy the full error text and send it to me, and I will fix it.

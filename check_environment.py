"""
Checks that your computer is ready to run the project.

    python check_environment.py
"""
import importlib
import platform
import sys


def check(name, attr="__version__"):
    try:
        module = importlib.import_module(name)
        print(f"  [OK]     {name:<12} {getattr(module, attr, '')}")
        return True
    except Exception as exc:
        print(f"  [MISSING] {name:<11} -> {type(exc).__name__}: {exc}")
        return False


def main():
    print("Python :", sys.version.split()[0], f"({platform.architecture()[0]}, {platform.system()})")
    ok = True
    if not (3, 9) <= sys.version_info[:2] <= (3, 11):
        print("  [WARNING] TensorFlow 2.15 needs Python 3.9, 3.10 or 3.11 (3.10 recommended).")
        ok = False
    if platform.architecture()[0] != "64bit":
        print("  [WARNING] A 64-bit Python is required for TensorFlow.")
        ok = False

    print("\nLibraries:")
    for name in ("numpy", "cv2", "PIL", "matplotlib", "tensorflow"):
        ok &= check(name)
    try:
        import tkinter
        print(f"  [OK]     tkinter      {tkinter.TkVersion}")
    except Exception as exc:
        print(f"  [MISSING] tkinter     -> {exc}  (re-install Python and keep 'tcl/tk' ticked)")
        ok = False

    print("\nProject folders:")
    import config
    for label, path in (("train data", config.TRAIN_DIR), ("test data", config.TEST_DIR),
                        ("model", config.MODEL_PATH)):
        print(f"  {label:<11} {path}   {'found' if path.exists() else 'not created yet'}")

    print("\nCamera:")
    try:
        import cv2
        cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW) \
            if sys.platform.startswith("win") else cv2.VideoCapture(config.CAMERA_INDEX)
        opened = cap.isOpened()
        cap.release()
        print(f"  camera {config.CAMERA_INDEX}:", "opened OK" if opened else
              "could NOT be opened (close other camera apps / try CAMERA_INDEX = 1)")
    except Exception as exc:
        print("  camera check failed:", exc)

    print("\nResult:", "everything needed is installed." if ok else "fix the items marked above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

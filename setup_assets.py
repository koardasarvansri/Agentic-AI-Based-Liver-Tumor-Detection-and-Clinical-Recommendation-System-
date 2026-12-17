"""
Finds your files automatically so you never copy anything by hand. Standard library only; run by RUN.bat / run.sh.

  1. fcn_resnet50_liver_segmentation.pth  -> copied next to app.py  (your trained baseline model)
  2. liver/train + liver/val              -> copied from your original project, or built from 3D-IRCADb if that is all you have
  3. liver_tumour/train + /val            -> built from an extracted 3D-IRCADb folder (PATIENT_DICOM + MASKS_DICOM, or their .zip files)

Searches Desktop, Downloads, Documents, OneDrive and the folders around this project (bounded by depth and time, never your whole disk).
An existing liver dataset is never overwritten.

Manual use:   python setup_assets.py                  (search the usual places)
              python setup_assets.py D:\\MyFolder      (also search this folder)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import zipfile

PTH = "fcn_resnet50_liver_segmentation.pth"
SKIP = {"venv", ".venv", ".git", "node_modules", "__pycache__", "site-packages", "appdata", "windows", "program files",
        "program files (x86)", "programdata", "$recycle.bin", "system volume information", "library", "applications",
        "studio_data", "weights"}
MIN_PTH_BYTES = 10 * 1024 * 1024


def project_dir():
    return os.path.dirname(os.path.abspath(__file__))


def default_roots(project):
    roots, p = [], project
    for _ in range(3):                                   # the folder next to / above this project
        p = os.path.dirname(p)
        roots.append(p)
    home = os.path.expanduser("~")
    for name in ("Desktop", "Downloads", "Documents"):
        roots.append(os.path.join(home, name))
    roots += [os.path.join(home, d, sub) for d in (os.listdir(home) if os.path.isdir(home) else []) if d.lower().startswith("onedrive")
              for sub in ("", "Desktop", "Downloads", "Documents")]
    seen, out = set(), []
    for r in roots:
        r = os.path.abspath(r)
        if os.path.isdir(r) and r not in seen and len(r) > 3:    # never a bare drive root such as C:\
            seen.add(r)
            out.append(r)
    return out


def _count_png(folder):
    try:
        return sum(1 for f in os.listdir(folder) if f.lower().endswith(".png") and not f.lower().endswith(("_mask.png", "_liver.png")))
    except OSError:
        return 0


def _is_dataset(path):
    return os.path.basename(path).lower() == "liver" and _count_png(os.path.join(path, "train")) >= 10


def have_dataset(project):
    return _is_dataset(os.path.join(project, "liver"))


def have_tumour_dataset(project):
    return _count_png(os.path.join(project, "liver_tumour", "train")) >= 10


def scan(roots, project, max_depth=7, seconds=90):
    """One bounded walk that collects everything we may need."""
    project = os.path.abspath(project)
    deadline = time.time() + seconds
    found = {"pth": [], "liver": [], "patient": [], "masks": [], "patient_zip": [], "masks_zip": []}

    def walk(d, depth):
        if time.time() > deadline or depth > max_depth:
            return
        try:
            entries = list(os.scandir(d))
        except OSError:
            return
        for e in entries:
            try:
                low = e.name.lower()
                if e.is_file(follow_symlinks=False):
                    if e.name == PTH and e.stat().st_size > MIN_PTH_BYTES and not os.path.abspath(e.path).startswith(project + os.sep):
                        found["pth"].append(e.path)
                    elif low == "patient_dicom.zip":
                        found["patient_zip"].append(e.path)
                    elif low == "masks_dicom.zip":
                        found["masks_zip"].append(e.path)
                elif e.is_dir(follow_symlinks=False) and low not in SKIP:
                    if os.path.abspath(e.path) == project:
                        continue
                    if low == "patient_dicom":
                        found["patient"].append(e.path)
                    elif low == "masks_dicom":
                        found["masks"].append(e.path)
                    elif _is_dataset(e.path):
                        found["liver"].append(e.path)
                    else:
                        walk(e.path, depth + 1)
            except OSError:
                continue

    for r in roots:
        walk(r, 0)
    return found


def _newest(lst):
    return max(lst, key=lambda p: os.path.getmtime(p)) if lst else None


def find_assets(roots, project, max_depth=7, seconds=90):
    """(model file or None, original liver dataset folder or None). Newest match wins; the project folder is ignored."""
    f = scan(roots, project, max_depth, seconds)
    return _newest(f["pth"]), _newest(f["liver"])


def _common_parent(a, b):
    try:
        c = os.path.commonpath([a, b])
    except ValueError:                                   # different drives
        return None
    return c if len(os.path.normpath(c).split(os.sep)) >= 2 and len(c) > 3 else None


def find_ircad(found):
    """Deepest folder that contains both PATIENT_DICOM and MASKS_DICOM, or (patient_zip, masks_zip) if only zips exist."""
    best = None
    for p in found["patient"]:
        for m in found["masks"]:
            c = _common_parent(p, m)
            if c and (best is None or len(c) > len(best)):
                best = c
    if best:
        return best, None
    if found["patient_zip"] and found["masks_zip"]:
        best_pair = None
        for pz in found["patient_zip"]:
            for mz in found["masks_zip"]:
                c = _common_parent(os.path.dirname(pz), os.path.dirname(mz))
                if c and (best_pair is None or len(c) > best_pair[0]):
                    best_pair = (len(c), pz, mz)
        if best_pair:
            return None, (best_pair[1], best_pair[2])
    return None, None


def _safe_extract(zip_path, dest):
    os.makedirs(dest, exist_ok=True)
    root = os.path.abspath(dest)
    with zipfile.ZipFile(zip_path) as zf:
        for m in zf.infolist():
            target = os.path.abspath(os.path.join(dest, m.filename))
            if not target.startswith(root + os.sep) and target != root:
                continue                                  # ignore path-traversal entries
            zf.extract(m, dest)


def materialize_zips(pz, mz, project):
    dest = os.path.join(project, "studio_data", "ircad_src")
    print("[setup] extracting the 3D-IRCADb inner zip files (one time)...")
    _safe_extract(pz, os.path.join(dest, "PATIENT_DICOM"))
    _safe_extract(mz, os.path.join(dest, "MASKS_DICOM"))
    return dest


def run_prepare(project, src, only):
    cmd = [sys.executable, os.path.join(project, "prepare_ircad_dataset.py"), "--src", src, "--out", project, "--only", only, "--overwrite"]
    print(f"[setup] building {'liver + tumour' if only == 'both' else only} training slices from 3D-IRCADb ...")
    return subprocess.run(cmd, cwd=project).returncode


def main(argv):
    project = project_dir()
    # The project trains its own FCN-ResNet50 (weights/fcn_resnet50.pth), so the disk is only searched for YOUR file
    # when neither exists yet.
    need_pth = not os.path.exists(os.path.join(project, PTH)) and not os.path.exists(os.path.join(project, "weights", "fcn_resnet50.pth"))
    need_liver = not have_dataset(project)
    need_tumour = not have_tumour_dataset(project)
    if not (need_pth or need_liver or need_tumour):
        print("[setup] model file and datasets already in place.")
        return 0
    print("[setup] looking for your files in the usual folders (up to ~1 minute)...")
    found = scan(default_roots(project) + [os.path.abspath(a) for a in argv], project)

    if need_pth:
        pth = _newest(found["pth"])
        if pth:
            shutil.copy2(pth, os.path.join(project, PTH))
            print(f"[setup] copied model:   {pth}")
        else:
            print(f"[setup] {PTH} was not found: no problem, the project trains its own FCN-ResNet50 automatically.")

    if need_liver:
        ds = _newest(found["liver"])
        if ds:
            for split in ("train", "val"):
                src = os.path.join(ds, split)
                if os.path.isdir(src):
                    shutil.copytree(src, os.path.join(project, "liver", split), dirs_exist_ok=True)
            print(f"[setup] copied liver dataset: {ds}")
            need_liver = False

    if need_liver or need_tumour:
        src, zips = find_ircad(found)
        if zips:
            src = materialize_zips(zips[0], zips[1], project)
        if src is None:
            print("[setup] note: no 3D-IRCADb folder (PATIENT_DICOM + MASKS_DICOM) found. Training data is only needed to train models; "
                  "analysis works without it.")
            return 0
        only = "both" if need_liver else "tumour"        # never overwrite an existing liver dataset
        if not need_tumour:
            only = "liver"
        print(f"[setup] found 3D-IRCADb: {src}")
        code = run_prepare(project, src, only)
        if code:
            print("[setup] dataset preparation did not complete. See the error above.")
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

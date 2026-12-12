# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for KTRI Traffic Counter AI (--onefile, --windowed)."""

from __future__ import annotations

import glob
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None
ROOT_DIR = os.path.abspath(SPECPATH)

datas = [
    (os.path.join(ROOT_DIR, "core", "ktri_botsort.yaml"), "core"),
]

# Bundle any local YOLO .pt model weights present in project root or models/
for pt_file in glob.glob(os.path.join(ROOT_DIR, "*.pt")):
    datas.append((pt_file, "."))
for pt_file in glob.glob(os.path.join(ROOT_DIR, "models", "*.pt")):
    datas.append((pt_file, "models"))

# Collect package data files required by Ultralytics (default.yaml, tracker configs) and EasyOCR
datas += collect_data_files("ultralytics")
datas += collect_data_files("easyocr")
datas += collect_data_files("certifi")

hiddenimports = [
    "ultralytics",
    "easyocr",
    "lapx",
    "lap",
    "win32com",
    "win32com.client",
    "win32api",
    "win32timezone",
    "pythoncom",
    "pywintypes",
    "cv2",
    "scipy",
    "scipy.optimize",
    "scipy.spatial",
    "PyQt6",
    "PyQt6.QtCore",
    "PyQt6.QtGui",
    "PyQt6.QtWidgets",
    "requests",
]
hiddenimports += collect_submodules("ultralytics")
hiddenimports += collect_submodules("easyocr")

a = Analysis(
    [os.path.join(ROOT_DIR, "main.py")],
    pathex=[ROOT_DIR],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["PyQt5", "tkinter"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="KTRI_Traffic_Counter",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # --windowed (no background console window)
    disable_windowed_traceback=False,
)

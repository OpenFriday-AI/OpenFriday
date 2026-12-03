# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller Specification for Friday AI Assistant
=================================================
Builds standalone single-binary packages:
- Windows: Friday.exe (windowed, no console window)
- macOS: Friday.app bundle
- Linux: Standalone binary executable
"""

import sys
import os

block_cipher = None

hidden_imports = [
    'PyQt6',
    'PyQt6.QtCore',
    'PyQt6.QtGui',
    'PyQt6.QtWidgets',
    'PySide6',
    'PySide6.QtCore',
    'PySide6.QtGui',
    'PySide6.QtWidgets',
    'friday_ui',
    'friday_ui.core',
    'friday_ui.core.config',
    'friday_ui.core.dbus_service',
    'friday_ui.core.i18n',
    'friday_ui.core.state',
    'friday_ui.core.task_model',
    'friday_ui.core.workers',
    'friday_ui.core.xdg',
    'friday_ui.ui',
    'friday_ui.ui.acoustic_wave',
    'friday_ui.ui.action_hud',
    'friday_ui.ui.assistant_window',
    'friday_ui.ui.harness_card',
    'friday_ui.ui.input_bar',
    'friday_ui.ui.settings_popover',
    'friday_ui.ui.task_tabs',
    'friday_ui.ui.tray',
    'friday_ui.ui.theme_bridge',
    'friday_ui.ui.ui_chips',
]

excludes = [
    'tkinter',
    'torch',
    'transformers',
    'accelerate',
    'scipy',
    'matplotlib',
    'pandas',
]

a = Analysis(
    ['interface.py'],
    pathex=['.'],
    binaries=[],
    datas=[('data', 'data'), ('../friday_harness/roles/*.md', 'friday_harness/roles')],
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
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
    name='Friday',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

if sys.platform == 'darwin':
    app = BUNDLE(
        exe,
        name='Friday.app',
        icon=None,
        bundle_identifier='io.friday.assistant',
        info_plist={
            'CFBundleName': 'Friday',
            'CFBundleDisplayName': 'Friday Assistant',
            'CFBundleIdentifier': 'io.friday.assistant',
            'CFBundleVersion': '1.0.0',
            'CFBundleShortVersionString': '1.0.0',
            'NSHighResolutionCapable': 'True',
            'NSSupportsAutomaticGraphicsSwitching': 'True',
        },
    )

# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller Specification for OpenFriday AI Assistant (v0.4)
==============================================================
Builds self-contained standalone packages bundling:
- Interface/friday_ui (PyQt6 desktop interface + data/icons)
- friday_harness (unified runtime, policy, tools, perception)
- friday_bridge (omni adapter, audio service, CLI)
- lfm3_inference_engines (llama.cpp engine wrappers)

Outputs:
- Windows: dist/Friday.exe (windowed, no console window)
- macOS:   dist/Friday.app bundle
- Linux:   dist/Friday standalone executable
"""

import os
import sys

try:
    from PyInstaller.utils.hooks import collect_submodules
except ImportError:
    def collect_submodules(pkg):
        return [pkg]

block_cipher = None

SPEC_DIR = os.path.abspath(SPECPATH) if 'SPECPATH' in globals() else os.path.abspath('.')
REPO_ROOT = os.path.abspath(os.path.join(SPEC_DIR, '..'))

# Ensure repo root is importable for collect_submodules
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if SPEC_DIR not in sys.path:
    sys.path.insert(0, SPEC_DIR)

APP_VERSION = os.environ.get('OPENFRIDAY_VERSION', '0.5.0').lstrip('v')

hidden_imports = [
    'PyQt6',
    'PyQt6.QtCore',
    'PyQt6.QtGui',
    'PyQt6.QtWidgets',
    'PyQt6.QtSvg',
    'PySide6',
    'PySide6.QtCore',
    'PySide6.QtGui',
    'PySide6.QtWidgets',
    'friday_ui',
    'friday_ui.core',
    'friday_ui.core.config',
    'friday_ui.core.conversation_history',
    'friday_ui.core.dbus_service',
    'friday_ui.core.execution_control',
    'friday_ui.core.i18n',
    'friday_ui.core.native_response',
    'friday_ui.core.request_context',
    'friday_ui.core.runtime_bridge',
    'friday_ui.core.state',
    'friday_ui.core.task_model',
    'friday_ui.core.workers',
    'friday_ui.core.xdg',
    'friday_ui.ui',
    'friday_ui.ui.acoustic_wave',
    'friday_ui.ui.action_hud',
    'friday_ui.ui.approval_card',
    'friday_ui.ui.assistant_window',
    'friday_ui.ui.desktop_components',
    'friday_ui.ui.desktop_theme',
    'friday_ui.ui.desktop_view',
    'friday_ui.ui.desktop_window',
    'friday_ui.ui.harness_card',
    'friday_ui.ui.input_bar',
    'friday_ui.ui.settings_popover',
    'friday_ui.ui.task_tabs',
    'friday_ui.ui.theme_bridge',
    'friday_ui.ui.tray',
    'friday_ui.ui.ui_chips',
    'friday_harness',
    'friday_harness.action_parser',
    'friday_harness.computer',
    'friday_harness.display',
    'friday_harness.grammars',
    'friday_harness.grounding',
    'friday_harness.knowledge_tools',
    'friday_harness.ledger',
    'friday_harness.mcp_client',
    'friday_harness.metrics',
    'friday_harness.mouse',
    'friday_harness.os_control',
    'friday_harness.os_permissions',
    'friday_harness.paths',
    'friday_harness.perception',
    'friday_harness.runtime',
    'friday_harness.runtime.context',
    'friday_harness.runtime.docked_plan',
    'friday_harness.runtime.events',
    'friday_harness.runtime.live_loop',
    'friday_harness.runtime.memory',
    'friday_harness.runtime.perception_service',
    'friday_harness.runtime.planning',
    'friday_harness.runtime.policy',
    'friday_harness.runtime.runtime',
    'friday_harness.runtime.scheduler',
    'friday_harness.runtime.service',
    'friday_harness.runtime.state',
    'friday_harness.runtime.tools',
    'friday_harness.runtime.turns',
    'friday_harness.safety',
    'friday_harness.sandbox',
    'friday_harness.telemetry',
    'friday_harness.tool_registry',
    'friday_harness.updater',
    'friday_bridge',
    'friday_bridge.audio_pipeline',
    'friday_bridge.audio_service',
    'friday_bridge.cli',
    'friday_bridge.inference_connector',
    'friday_bridge.omni_adapter',
    'friday_bridge.omni_adapter',
    'friday_bridge.realtime_client',
    'lfm3_inference_engines',
    'lfm3_inference_engines.engines',
    'lfm3_inference_engines.engines.llamacpp_engine',
]

for _pkg in ('friday_ui', 'friday_harness', 'friday_bridge', 'lfm3_inference_engines'):
    try:
        hidden_imports.extend(collect_submodules(_pkg))
    except Exception:
        pass

# Deduplicate while preserving order
hidden_imports = list(dict.fromkeys(hidden_imports))

excludes = [
    'tkinter',
    'torch',
    'transformers',
    'accelerate',
    'scipy',
    'matplotlib',
    'pandas',
]

datas = [
    (os.path.join(SPEC_DIR, 'data'), 'data'),
]

# Platform-specific icon, manifest, and signing resolution
exe_icon = None
bundle_icon = None
win_manifest = None
win_uiaccess = False
mac_codesign_identity = os.environ.get('OPENFRIDAY_CODESIGN_IDENTITY') or None
mac_entitlements = None
if sys.platform == 'win32':
    win_ico = os.path.join(SPEC_DIR, 'data', 'icons', 'io.friday.assistant.ico')
    if os.path.isfile(win_ico):
        exe_icon = win_ico
    cand_manifest = os.path.join(REPO_ROOT, 'packaging', 'windows', 'openfriday.manifest')
    if os.path.isfile(cand_manifest):
        win_manifest = cand_manifest
    win_uiaccess = os.environ.get('OPENFRIDAY_WINDOWS_UIACCESS', '').strip() == '1'
elif sys.platform == 'darwin':
    mac_icns = os.path.join(SPEC_DIR, 'data', 'icons', 'io.friday.assistant.icns')
    if os.path.isfile(mac_icns):
        exe_icon = mac_icns
        bundle_icon = mac_icns
    cand_entitlements = os.path.join(REPO_ROOT, 'packaging', 'macos', 'entitlements.plist')
    if os.path.isfile(cand_entitlements):
        mac_entitlements = cand_entitlements

a = Analysis(
    [os.path.join(SPEC_DIR, 'interface.py')],
    pathex=[SPEC_DIR, REPO_ROOT],
    binaries=[],
    datas=datas,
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
    icon=exe_icon,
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
    codesign_identity=mac_codesign_identity,
    entitlements_file=mac_entitlements,
    manifest=win_manifest,
    uac_admin=False,
    uac_uiaccess=win_uiaccess,
)

if sys.platform == 'darwin':
    app = BUNDLE(
        exe,
        name='Friday.app',
        icon=bundle_icon,
        bundle_identifier='io.friday.assistant',
        info_plist={
            'CFBundleName': 'Friday',
            'CFBundleDisplayName': 'OpenFriday Assistant',
            'CFBundleIdentifier': 'io.friday.assistant',
            'CFBundleVersion': APP_VERSION,
            'CFBundleShortVersionString': APP_VERSION,
            'CFBundlePackageType': 'APPL',
            'LSMinimumSystemVersion': '12.0',
            'NSHighResolutionCapable': True,
            'NSSupportsAutomaticGraphicsSwitching': True,
            'NSMicrophoneUsageDescription': (
                'OpenFriday uses the microphone for live voice mode and voice commands.'
            ),
            'NSScreenCaptureUsageDescription': (
                'OpenFriday inspects the active screen to assist with visual desktop tasks.'
            ),
            'NSAppleEventsUsageDescription': (
                'OpenFriday sends Apple Events to automate desktop applications on your behalf.'
            ),
            'NSInputMonitoringUsageDescription': (
                'OpenFriday monitors global keyboard shortcuts so you can summon or stop the assistant.'
            ),
        },
    )

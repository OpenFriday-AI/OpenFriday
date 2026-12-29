"""
Contract & unit tests for OpenFriday v0.2 cross-platform installers,
unified launchers, llama.cpp provisioning, native OS packages, and release CI.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import plistlib
import py_compile
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_install_llama_module():
    script_path = REPO_ROOT / "scripts" / "install_llama_cpp.py"
    spec = importlib.util.spec_from_file_location("install_llama_cpp", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. scripts/install_llama_cpp.py tests
# ---------------------------------------------------------------------------


def test_install_llama_cpp_uses_stdlib_only():
    src = (REPO_ROOT / "scripts" / "install_llama_cpp.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    if not stdlib:
        pytest.skip("sys.stdlib_module_names unavailable")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib, f"Non-stdlib import found: {top}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top in stdlib, f"Non-stdlib import found: {top}"


def test_install_llama_cpp_platform_normalization():
    mod = _load_install_llama_module()

    assert mod.normalize_os("Linux") == "linux"
    assert mod.normalize_os("Darwin") == "darwin"
    assert mod.normalize_os("Windows") == "windows"
    assert mod.normalize_os("win32") == "windows"

    assert mod.normalize_arch("x86_64") == "x86_64"
    assert mod.normalize_arch("AMD64") == "x86_64"
    assert mod.normalize_arch("aarch64") == "arm64"
    assert mod.normalize_arch("arm64") == "arm64"

    info = mod.detect_platform(backend_override="vulkan")
    assert info.os_name in ("linux", "darwin", "windows")
    assert info.arch in ("x86_64", "arm64")
    assert info.gpu_backend == "vulkan"


def test_install_llama_cpp_asset_selection():
    mod = _load_install_llama_module()
    sample_assets = [
        {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.invalid/cudart.zip"},
        {"name": "llama-b5000-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://example.invalid/ubuntu-cpu.tar.gz"},
        {"name": "llama-b5000-bin-ubuntu-vulkan-x64.tar.gz", "browser_download_url": "https://example.invalid/ubuntu-vk.tar.gz"},
        {"name": "llama-b5000-bin-ubuntu-arm64.tar.gz", "browser_download_url": "https://example.invalid/ubuntu-arm64.tar.gz"},
        {"name": "llama-b5000-bin-macos-arm64.tar.gz", "browser_download_url": "https://example.invalid/macos-arm64.tar.gz"},
        {"name": "llama-b5000-bin-macos-x64.tar.gz", "browser_download_url": "https://example.invalid/macos-x64.tar.gz"},
        {"name": "llama-b5000-bin-win-vulkan-x64.zip", "browser_download_url": "https://example.invalid/win-vk.zip"},
        {"name": "llama-b5000-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.invalid/win-cuda.zip"},
        {"name": "llama-b5000-bin-win-cpu-x64.zip", "browser_download_url": "https://example.invalid/win-cpu.zip"},
        {"name": "llama-b5000-xcframework.zip", "browser_download_url": "https://example.invalid/xc.zip"},
    ]

    assert mod.select_release_asset(sample_assets, "linux", "x86_64", "vulkan")["name"] == "llama-b5000-bin-ubuntu-vulkan-x64.tar.gz"
    assert mod.select_release_asset(sample_assets, "linux", "x86_64", "cpu")["name"] == "llama-b5000-bin-ubuntu-x64.tar.gz"
    assert mod.select_release_asset(sample_assets, "linux", "arm64", "cpu")["name"] == "llama-b5000-bin-ubuntu-arm64.tar.gz"
    assert mod.select_release_asset(sample_assets, "darwin", "arm64", "metal")["name"] == "llama-b5000-bin-macos-arm64.tar.gz"
    assert mod.select_release_asset(sample_assets, "darwin", "x86_64", "metal")["name"] == "llama-b5000-bin-macos-x64.tar.gz"
    assert mod.select_release_asset(sample_assets, "windows", "x86_64", "vulkan")["name"] == "llama-b5000-bin-win-vulkan-x64.zip"
    assert mod.select_release_asset(sample_assets, "windows", "x86_64", "cuda")["name"] == "llama-b5000-bin-win-cuda-12.4-x64.zip"
    assert mod.select_release_asset(sample_assets, "windows", "x86_64", "cpu")["name"] == "llama-b5000-bin-win-cpu-x64.zip"


def test_install_llama_cpp_existing_binary_and_dry_run(tmp_path: Path):
    mod = _load_install_llama_module()

    empty_dir = tmp_path / "empty_bin"
    empty_dir.mkdir()
    assert mod.find_existing_llama_server(target_dir=empty_dir, os_name="linux", search_path="") is None

    host_os = "windows" if sys.platform == "win32" else ("darwin" if sys.platform == "darwin" else "linux")
    fake_name = "llama-server.exe" if host_os == "windows" else "llama-server"
    fake_bin = empty_dir / fake_name
    fake_bin.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    found = mod.find_existing_llama_server(target_dir=empty_dir, os_name=host_os, search_path="")
    assert found == fake_bin.resolve()

    # CLI --dry-run --json should exit 0 and report already_installed
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "install_llama_cpp.py"), "--dry-run", "--json", "--target-dir", str(empty_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "already_installed"
    assert payload["existing_binary"] == str(fake_bin.resolve())


def test_install_llama_cpp_archive_extraction_and_path_traversal(tmp_path: Path):
    mod = _load_install_llama_module()

    # 1. Valid .tar.gz archive
    tar_path = tmp_path / "llama-test.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel, content in (("build/bin/llama-server", b"#!/bin/sh\n"), ("build/bin/libggml.so", b"ELF")):
            info = tarfile.TarInfo(name=rel)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))

    out_linux = tmp_path / "out_linux"
    installed = mod.extract_and_install_archive(tar_path, out_linux, os_name="linux")
    assert installed.name == "llama-server"
    assert installed.exists()
    if sys.platform != "win32":
        assert bool(installed.stat().st_mode & stat.S_IXUSR)
    assert (out_linux / "libggml.so").exists()

    # 2. Valid .zip archive (Windows)
    zip_path = tmp_path / "llama-win.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("llama-server.exe", b"MZ")
        zf.writestr("ggml.dll", b"MZ")

    out_win = tmp_path / "out_win"
    installed_win = mod.extract_and_install_archive(zip_path, out_win, os_name="windows")
    assert installed_win.name == "llama-server.exe"
    assert (out_win / "ggml.dll").exists()

    # 3. Path traversal rejection
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", b"bad")

    with pytest.raises(ValueError, match="Unsafe zip member path"):
        mod.extract_and_install_archive(evil_zip, tmp_path / "out_evil", os_name="linux")


def test_install_llama_cpp_fallback_guidance():
    mod = _load_install_llama_module()
    assert "brew install llama.cpp" in mod.fallback_guidance(mod.PlatformInfo("darwin", "arm64", "metal"))
    assert "winget" in mod.fallback_guidance(mod.PlatformInfo("windows", "x86_64", "vulkan"))
    assert "GGML_VULKAN" in mod.fallback_guidance(mod.PlatformInfo("linux", "x86_64", "vulkan"))


# ---------------------------------------------------------------------------
# 2. Shell script syntax & installer/runner contracts
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="bash -n requires POSIX bash, not WSL stub")
@pytest.mark.parametrize(
    "rel_path",
    [
        "scripts/install_linux.sh",
        "scripts/install_macos.sh",
        "scripts/run_linux.sh",
        "scripts/run_macos.sh",
        "packaging/debian/postinst",
        "packaging/debian/build_deb.sh",
        "packaging/rpm/build_rpm.sh",
        "packaging/macos/build_dmg.sh",
        "packaging/arch/PKGBUILD",
    ],
)
def test_shell_scripts_bash_syntax(rel_path: str):
    path = REPO_ROOT / rel_path
    assert path.is_file(), f"Missing script: {rel_path}"
    res = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"bash -n failed for {rel_path}:\n{res.stderr}"


def test_installers_contain_required_flags_and_packages():
    linux = (REPO_ROOT / "scripts" / "install_linux.sh").read_text(encoding="utf-8")
    for token in (
        "apt-get",
        "dnf",
        "pacman",
        "libxcb-cursor0",
        "xcb-util-cursor",
        "--with-voice",
        "--with-extras",
        "--skip-llama",
        "install_llama_cpp.py",
        "faster-whisper",
        "openpyxl",
        "evdev",
        "io.friday.assistant.desktop",
        "io.friday.assistant.svg",
        "org.friday.Assistant.service",
    ):
        assert token in linux, f"Missing '{token}' in scripts/install_linux.sh"

    macos = (REPO_ROOT / "scripts" / "install_macos.sh").read_text(encoding="utf-8")
    for token in (
        "arm64",
        "x86_64",
        "brew",
        "llama.cpp",
        "install_llama_cpp.py",
        "--skip-llama",
        "--with-voice",
        "--with-extras",
        "OpenFriday.app",
        "Accessibility",
        "Screen Recording",
        "Microphone",
    ):
        assert token in macos, f"Missing '{token}' in scripts/install_macos.sh"

    windows = (REPO_ROOT / "scripts" / "install_windows.ps1").read_text(encoding="utf-8")
    for token in (
        "-SkipLlama",
        "-WithVoice",
        "-WithExtras",
        "-NoShortcuts",
        "install_llama_cpp.py",
        "faster-whisper",
        "openpyxl",
        "WScript.Shell",
        "OpenFriday.lnk",
    ):
        assert token in windows, f"Missing '{token}' in scripts/install_windows.ps1"


def test_unified_runners_default_to_ui_and_support_bridge_flags():
    for rel_path in ("scripts/run_linux.sh", "scripts/run_macos.sh", "scripts/run_windows.bat"):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "interface.py" in text, f"{rel_path} should launch Interface/interface.py by default"
        assert "bridge.py" in text, f"{rel_path} should support routing to bridge.py"
        for flag in ("--daemon", "--cli", "--status", "--prompt"):
            assert flag in text, f"{rel_path} missing bridge routing flag {flag}"


# ---------------------------------------------------------------------------
# 3. PyInstaller spec, build_dist.py, native packages & release.yml
# ---------------------------------------------------------------------------


def test_python_packaging_scripts_compile():
    for rel_path in ("scripts/install_llama_cpp.py", "Interface/build_dist.py"):
        py_compile.compile(str(REPO_ROOT / rel_path), doraise=True)

    spec_src = (REPO_ROOT / "Interface" / "friday.spec").read_text(encoding="utf-8")
    ast.parse(spec_src)
    for token in (
        "friday_harness",
        "friday_harness.runtime",
        "friday_bridge",
        "lfm3_inference_engines",
        "NSMicrophoneUsageDescription",
        "NSScreenCaptureUsageDescription",
        "io.friday.assistant",
    ):
        assert token in spec_src, f"Interface/friday.spec missing '{token}'"


def test_native_packaging_metadata_valid():
    # Debian control
    deb_ctrl = (REPO_ROOT / "packaging" / "debian" / "control").read_text(encoding="utf-8")
    for field in ("Package: openfriday", "Version:", "Architecture:", "Maintainer:", "Depends:", "Description:"):
        assert field in deb_ctrl

    # RPM spec
    rpm_spec = (REPO_ROOT / "packaging" / "rpm" / "openfriday.spec").read_text(encoding="utf-8")
    for section in ("Name:", "Version:", "Release:", "License:", "Requires:", "%install", "%files", "%changelog"):
        assert section in rpm_spec

    # Arch PKGBUILD
    pkgbuild = (REPO_ROOT / "packaging" / "arch" / "PKGBUILD").read_text(encoding="utf-8")
    for key in ("pkgname=openfriday", "pkgver=", "pkgrel=", "arch=", "license=", "depends=", "package()"):
        assert key in pkgbuild

    # macOS Info.plist
    plist_bytes = (REPO_ROOT / "packaging" / "macos" / "Info.plist").read_bytes()
    plist_data = plistlib.loads(plist_bytes)
    assert plist_data["CFBundleIdentifier"] == "io.friday.assistant"
    assert "NSMicrophoneUsageDescription" in plist_data
    assert "NSScreenCaptureUsageDescription" in plist_data
    assert plist_data["NSHighResolutionCapable"] is True

    # Windows Inno Setup
    iss = (REPO_ROOT / "packaging" / "windows" / "openfriday.iss").read_text(encoding="utf-8")
    for section in ("[Setup]", "[Files]", "[Icons]", "[Run]", "Friday.exe", "OpenFriday-Setup-"):
        assert section in iss


def test_github_release_workflow_structure():
    wf_path = REPO_ROOT / ".github" / "workflows" / "release.yml"
    assert wf_path.is_file()
    text = wf_path.read_text(encoding="utf-8")

    # Parse YAML if PyYAML is available
    try:
        import yaml  # type: ignore
        parsed = yaml.safe_load(text)
        assert isinstance(parsed, dict)
        assert "jobs" in parsed
        for job_id in ("build-linux", "build-macos", "build-windows", "publish-release"):
            assert job_id in parsed["jobs"]
    except ImportError:
        pass

    for token in (
        "'v*'",
        "workflow_dispatch",
        "build_deb.sh",
        "build_rpm.sh",
        "build_dmg.sh",
        "openfriday.iss",
        "SHA256SUMS.txt",
        "arm64",
        "x86_64",
    ):
        assert token in text, f".github/workflows/release.yml missing '{token}'"


def test_check_permissions_stdlib_only_and_cross_platform_json():
    script = REPO_ROOT / "scripts" / "check_permissions.py"
    assert script.is_file()

    tree = ast.parse(script.read_text(encoding="utf-8"))
    stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in stdlib
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in stdlib

    for target_os, expected_check in (
        ("linux", "display_session"),
        ("windows", "microphone_privacy"),
        ("macos", "macos_accessibility"),
    ):
        proc = subprocess.run(
            [sys.executable, str(script), "--os", target_os, "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        names = [c["name"] for c in data["checks"]]
        assert expected_check in names


def test_install_linux_has_opt_in_wayland_permission_setup():
    text = (REPO_ROOT / "scripts" / "install_linux.sh").read_text(encoding="utf-8")
    for token in (
        "--setup-permissions",
        "--skip-permissions",
        "--legacy-input-group",
        "setup_uinput.sh",
        "check_permissions.py",
    ):
        assert token in text, f"scripts/install_linux.sh missing '{token}'"
    rule_text = (REPO_ROOT / "packaging" / "linux" / "80-openfriday-uinput.rules").read_text(encoding="utf-8")
    assert 'TAG+="uaccess"' in rule_text
    assert 'GROUP="input"' not in rule_text

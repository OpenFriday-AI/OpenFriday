"""
Friday Harness - OS & Application Control Module
================================================
Cross-platform application launching, window inspection, and OS notifications.
"""

import os
import platform
import signal
import subprocess
import shutil
import re
import time
from typing import Optional, Dict, Any, List, Tuple


class OsController:
    """Manages application lifecycles, active window checks, and OS operations."""

    def __init__(self, clipboard_controller: Optional[Any] = None):
        self.system = platform.system()
        self._spawned_processes: List[Any] = []
        self._last_focused_window: Optional[Tuple[str, str, float]] = None  # (id, title, monotonic_ts)
        self._ensure_desktop_env()

    @staticmethod
    def is_headless() -> bool:
        """Returns True when FRIDAY_HEADLESS is enabled in the environment."""
        return os.environ.get("FRIDAY_HEADLESS", "").strip().lower() in ("1", "true", "yes")

    def _track_process(self, proc: Any) -> Any:
        """Tracks a spawned subprocess.Popen-like process for test-only cleanup."""
        if proc is not None and hasattr(proc, "poll") and hasattr(proc, "pid"):
            self._spawned_processes.append(proc)
        return proc

    def close_spawned_apps(self, timeout: float = 2.0) -> int:
        """
        Test-only cleanup hook: terminates any tracked processes spawned by this
        OsController (never called during normal assistant operation).
        Returns the count of processes closed.
        """
        tracked = list(self._spawned_processes)
        self._spawned_processes.clear()
        closed = 0
        my_pid = os.getpid()
        my_pgid: Optional[int] = None
        if os.name == "posix" and hasattr(os, "getpgrp"):
            try:
                my_pgid = os.getpgrp()
            except Exception:
                my_pgid = None

        for proc in tracked:
            if proc is None or not hasattr(proc, "poll"):
                continue
            try:
                if proc.poll() is not None:
                    continue
            except Exception:
                continue

            pid = getattr(proc, "pid", None)
            if pid == my_pid:
                continue

            terminated = False
            if (
                os.name == "posix"
                and isinstance(pid, int)
                and pid > 0
                and hasattr(os, "getpgid")
                and hasattr(os, "killpg")
            ):
                try:
                    pgid = os.getpgid(pid)
                    if pgid != my_pid and pgid != my_pgid:
                        os.killpg(pgid, signal.SIGTERM)
                        terminated = True
                except ProcessLookupError:
                    closed += 1
                    continue
                except Exception:
                    terminated = False

            if not terminated:
                try:
                    proc.terminate()
                    terminated = True
                except ProcessLookupError:
                    closed += 1
                    continue
                except Exception:
                    continue

            exited = False
            try:
                if hasattr(proc, "wait"):
                    proc.wait(timeout=max(0.05, float(timeout)))
                exited = proc.poll() is not None
            except subprocess.TimeoutExpired:
                exited = False
            except Exception:
                try:
                    exited = proc.poll() is not None
                except Exception:
                    exited = False

            if not exited:
                killed = False
                if (
                    os.name == "posix"
                    and isinstance(pid, int)
                    and pid > 0
                    and hasattr(os, "getpgid")
                    and hasattr(os, "killpg")
                ):
                    try:
                        pgid = os.getpgid(pid)
                        if pgid != my_pid and pgid != my_pgid:
                            os.killpg(pgid, signal.SIGKILL)
                            killed = True
                    except ProcessLookupError:
                        killed = True
                    except Exception:
                        killed = False
                if not killed:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    if hasattr(proc, "wait"):
                        proc.wait(timeout=1.0)
                except Exception:
                    pass

            closed += 1
        return closed

    @staticmethod
    def _ensure_desktop_env() -> Dict[str, str]:
        """Ensures Wayland and D-Bus session environment variables are populated on Linux."""
        if platform.system() != "Linux":
            return os.environ.copy()
        try:
            uid = os.getuid() if hasattr(os, "getuid") else 1000
            runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
            os.environ.setdefault("XDG_RUNTIME_DIR", runtime_dir)
            bus_path = f"{runtime_dir}/bus"
            if "DBUS_SESSION_BUS_ADDRESS" not in os.environ:
                os.environ["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus_path}"
            if "WAYLAND_DISPLAY" not in os.environ:
                os.environ["WAYLAND_DISPLAY"] = "wayland-1"
        except Exception:
            pass
        return os.environ.copy()

    def open_folder(
        self,
        folder_path: str,
        select_file: Optional[str] = None,
        auto_focus: bool = True
    ) -> bool:
        """
        Opens a folder in the desktop file manager (Dolphin, Nautilus, Thunar, Explorer, Finder)
        and brings the file manager window to the foreground.
        """
        env = self._ensure_desktop_env()
        target = os.path.expanduser(folder_path.strip()) if folder_path else ""
        if not target:
            return False
        if self.is_headless():
            return True

        opened = False
        fm_name = "dolphin"
        try:
            if self.system == "Darwin":
                if select_file and os.path.exists(select_file):
                    self._track_process(subprocess.Popen(["open", "-R", select_file], start_new_session=True))
                else:
                    self._track_process(subprocess.Popen(["open", target], start_new_session=True))
                opened = True
                fm_name = "Finder"
            elif self.system == "Windows":
                if select_file and os.path.exists(select_file):
                    self._track_process(subprocess.Popen(["explorer", f"/select,{select_file}"]))
                else:
                    self._track_process(subprocess.Popen(["explorer", target]))
                opened = True
                fm_name = "explorer"
            elif self.system == "Linux":
                for candidate_fm in ("dolphin", "nautilus", "thunar", "pcmanfm", "nemo"):
                    fm_bin = shutil.which(candidate_fm)
                    if fm_bin:
                        fm_name = candidate_fm
                        cmd = [fm_bin]
                        if candidate_fm == "dolphin" and not select_file and self.is_app_running("dolphin"):
                            cmd.append("--new-tab")
                        if candidate_fm in ("dolphin", "nautilus") and select_file and os.path.exists(select_file):
                            cmd.extend(["--select", select_file])
                        else:
                            cmd.append(target)
                        self._track_process(subprocess.Popen(
                            cmd,
                            env=env,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            start_new_session=True,
                        ))
                        opened = True
                        break
                if not opened and shutil.which("xdg-open"):
                    self._track_process(subprocess.Popen(
                        ["xdg-open", target],
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    ))
                    opened = True
        except Exception:
            opened = False

        if opened and auto_focus:
            time.sleep(0.35)
            self.focus_window(fm_name)
        return opened

    def open_file(
        self,
        file_path: str,
        app: str = "auto",
        auto_focus: bool = True
    ) -> bool:
        """
        Opens a file in the appropriate desktop application (LibreOffice, Kate, KWrite, Firefox, etc.)
        and focuses the application window.
        """
        env = self._ensure_desktop_env()
        target = os.path.expanduser(file_path.strip()) if file_path else ""
        if not target or not os.path.exists(target):
            return False
        if self.is_headless():
            return True

        ext = os.path.splitext(target)[1].lower()
        opened = False
        focus_key = ""

        try:
            if self.system == "Linux":
                if app != "auto" and shutil.which(app):
                    self._track_process(subprocess.Popen(
                        [shutil.which(app), target],
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    ))
                    opened = True
                    focus_key = app
                elif ext in (".csv", ".tsv", ".ods", ".xlsx", ".xls") and shutil.which("libreoffice"):
                    self._track_process(subprocess.Popen(
                        ["libreoffice", "--calc", "--nologo", target],
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    ))
                    opened = True
                    focus_key = "libreoffice"
                elif ext in (".docx", ".doc", ".odt", ".rtf", ".pptx", ".ppt", ".odp") and shutil.which("libreoffice"):
                    self._track_process(subprocess.Popen(
                        ["libreoffice", "--nologo", target],
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    ))
                    opened = True
                    focus_key = "libreoffice"
                elif ext in (".md", ".txt", ".eml", ".ics", ".json", ".py", ".log"):
                    for editor in ("kate", "kwrite", "gedit", "mousepad"):
                        ed_bin = shutil.which(editor)
                        if ed_bin:
                            self._track_process(subprocess.Popen(
                                [ed_bin, target],
                                env=env,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                start_new_session=True,
                            ))
                            opened = True
                            focus_key = editor
                            break
                elif ext in (".html", ".htm"):
                    for browser in ("firefox", "google-chrome", "chromium", "brave"):
                        b_bin = shutil.which(browser)
                        if b_bin:
                            self._track_process(subprocess.Popen(
                                [b_bin, target],
                                env=env,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                start_new_session=True,
                            ))
                            opened = True
                            focus_key = browser
                            break

                if not opened and shutil.which("xdg-open"):
                    self._track_process(subprocess.Popen(
                        ["xdg-open", target],
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    ))
                    opened = True
                    focus_key = os.path.basename(target)
            else:
                opened = self.open_app(target, auto_focus=auto_focus)
        except Exception:
            opened = False

        if opened and auto_focus and focus_key:
            time.sleep(0.35)
            self.focus_window(focus_key)
        return opened

    def _open_url_linux(self, url: str) -> bool:
        """Opens a URL on Linux using the installed desktop browser directly or xdg-open."""
        if self.is_headless():
            return True
        env = self._ensure_desktop_env()
        for browser in ("firefox", "google-chrome", "chromium", "brave-browser", "epiphany"):
            b_bin = shutil.which(browser)
            if b_bin:
                self._track_process(subprocess.Popen(
                    [b_bin, url],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                ))
                return True
        if shutil.which("xdg-open"):
            self._track_process(subprocess.Popen(
                ["xdg-open", url],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            ))
            return True
        return False

    def open_app(self, app_name: str, auto_focus: bool = True) -> bool:
        """
        Launches an application or URL across macOS, Windows, or Linux.
        Examples: 'spotify', 'google chrome', 'https://github.com', 'notepad'
        """
        env = self._ensure_desktop_env()
        app = app_name.strip()
        if not app:
            return False
        if self.is_headless():
            return True

        opened = False
        try:
            if self.system == "Darwin":  # macOS
                if app.startswith(("http://", "https://", "file://")):
                    self._track_process(subprocess.Popen(["open", app], start_new_session=True))
                else:
                    self._track_process(subprocess.Popen(["open", "-a", app], start_new_session=True))
                opened = True

            elif self.system == "Windows":
                if app.startswith(("http://", "https://", "file://")):
                    if hasattr(os, "startfile"):
                        os.startfile(app)
                    else:
                        self._track_process(subprocess.Popen(["cmd", "/c", "start", "", app]))
                else:
                    if os.path.exists(app) and hasattr(os, "startfile"):
                        os.startfile(app)
                    else:
                        self._track_process(subprocess.Popen(["cmd", "/c", "start", "", app]))
                opened = True

            elif self.system == "Linux":
                if app.startswith(("http://", "https://", "file://")):
                    opened = self._open_url_linux(app)

                # Special handling for Spotify on Linux:
                elif app.lower() == "spotify":
                    bin_path = shutil.which("spotify")
                    if bin_path:
                        self._track_process(subprocess.Popen([bin_path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                        opened = True
                    elif shutil.which("gtk-launch"):
                        res = subprocess.run(["gtk-launch", "spotify"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        if res.returncode == 0:
                            opened = True
                    if not opened:
                        opened = self._open_url_linux("https://open.spotify.com")

                # Special handling for YouTube on Linux:
                elif app.lower() in ("youtube", "youtube.com"):
                    opened = self._open_url_linux("https://www.youtube.com")

                # Special handling for Discord, Microsoft Teams, WhatsApp Web, Slack, and Webmail:
                elif app.lower() in ("discord", "discord.com"):
                    bin_path = shutil.which("discord") or shutil.which("vesktop")
                    if bin_path:
                        self._track_process(subprocess.Popen([bin_path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                        opened = True
                    else:
                        opened = self._open_url_linux("https://discord.com/app")

                elif app.lower() in ("teams", "microsoft teams", "ms teams"):
                    bin_path = shutil.which("teams-for-linux") or shutil.which("teams")
                    if bin_path:
                        self._track_process(subprocess.Popen([bin_path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                        opened = True
                    else:
                        opened = self._open_url_linux("https://teams.microsoft.com")

                elif app.lower() in ("whatsapp", "whatsapp web", "web.whatsapp.com"):
                    opened = self._open_url_linux("https://web.whatsapp.com")

                elif app.lower() in ("slack", "slack.com"):
                    bin_path = shutil.which("slack")
                    if bin_path:
                        self._track_process(subprocess.Popen([bin_path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                        opened = True
                    else:
                        opened = self._open_url_linux("https://app.slack.com/client")

                elif app.lower() in ("gmail", "email", "mail"):
                    bin_path = shutil.which("thunderbird") or shutil.which("kmail")
                    if bin_path and app.lower() != "gmail":
                        self._track_process(subprocess.Popen([bin_path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                        opened = True
                    else:
                        opened = self._open_url_linux("https://mail.google.com")

                elif app.lower() in ("clock", "timer", "alarm", "pomodoro", "kclock"):
                    for c_bin in ("kclock", "gnome-clocks"):
                        bin_path = shutil.which(c_bin)
                        if bin_path:
                            self._track_process(subprocess.Popen([bin_path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                            opened = True
                            break
                    if not opened:
                        opened = self._open_url_linux("https://vclock.com/timer/")

                elif app.lower() in ("text editor", "editor", "notepad", "kate", "kwrite", "notes"):
                    for ed_bin in ("kate", "kwrite", "gedit", "mousepad"):
                        bin_path = shutil.which(ed_bin)
                        if bin_path:
                            self._track_process(subprocess.Popen([bin_path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                            opened = True
                            break

                elif app.lower() in ("presentation", "slides", "powerpoint", "impress", "libreoffice impress"):
                    bin_path = shutil.which("libreoffice")
                    if bin_path:
                        self._track_process(subprocess.Popen([bin_path, "--impress", "--nologo"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                        opened = True
                    else:
                        opened = self._open_url_linux("https://docs.google.com/presentation")

                elif app.lower() in ("calendar", "korganizer"):
                    for cal_bin in ("korganizer", "gnome-calendar"):
                        bin_path = shutil.which(cal_bin)
                        if bin_path:
                            self._track_process(subprocess.Popen([bin_path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                            opened = True
                            break
                    if not opened:
                        opened = self._open_url_linux("https://calendar.google.com")

                elif app.lower() in ("files", "file manager", "dolphin", "explorer"):
                    opened = self.open_folder("~", auto_focus=False)

                elif app.lower() in ("browser", "web browser", "web"):
                    for b_bin in ("firefox", "google-chrome", "chromium", "brave-browser"):
                        bin_path = shutil.which(b_bin)
                        if bin_path:
                            self._track_process(subprocess.Popen([bin_path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                            opened = True
                            break

                else:
                    # Try gtk-launch first (e.g. gtk-launch spotify)
                    if shutil.which("gtk-launch"):
                        res = subprocess.run(["gtk-launch", app], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        if res.returncode == 0:
                            opened = True

                    # Try direct executable
                    if not opened:
                        bin_path = shutil.which(app.lower()) or shutil.which(app.lower().replace(" ", "-"))
                        if bin_path:
                            self._track_process(subprocess.Popen([bin_path], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                            opened = True

                    # Only use xdg-open fallback if it looks like a URL, file path, or custom URI scheme
                    if not opened and ("." in app or "/" in app or ":" in app):
                        self._track_process(subprocess.Popen(["xdg-open", app], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
                        opened = True

        except Exception:
            return False

        if opened and auto_focus:
            time.sleep(0.5)
            self.focus_window(app)

        return opened

    def is_app_running(self, app_name: str) -> bool:
        """Checks if an application process is active in the OS."""
        clean = app_name.strip().lower()
        if not clean:
            return False
        try:
            if self.system in ("Linux", "Darwin"):
                res = subprocess.run(
                    ["pgrep", "-f", clean],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True
                )
                return res.returncode == 0 and bool(res.stdout.strip())
            elif self.system == "Windows":
                res = subprocess.run(
                    ["tasklist", "/fi", f"imagename eq {clean}*"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True
                )
                return clean in res.stdout.lower()
        except Exception:
            pass
        return False

    def focus_window(self, query: str) -> bool:
        """
        Brings the application or browser window matching query to the foreground and focuses input.
        Supports:
          - Linux KDE Plasma 6 & 5 (Wayland & X11) via KWin D-Bus /WindowsRunner
          - Linux X11 via wmctrl or xdotool
          - Windows via PowerShell AppActivate
          - macOS via AppleScript
        """
        self._ensure_desktop_env()
        clean_q = query.strip()
        if not clean_q:
            return False

        # Strip URL protocol if a URL was passed
        if clean_q.startswith("http://") or clean_q.startswith("https://"):
            from urllib.parse import urlparse
            parsed = urlparse(clean_q)
            clean_q = parsed.netloc or clean_q
            # e.g. open.spotify.com -> spotify
            for domain in ("spotify", "youtube", "discord", "teams", "whatsapp", "slack", "telegram", "gmail", "outlook", "github", "google", "netflix"):
                if domain in clean_q:
                    clean_q = domain
                    break

        try:
            if self.system == "Linux":
                # 1. KDE Plasma 6 & 5 via KWin /WindowsRunner (native Wayland window activation)
                for qdbus_cmd in ("qdbus6", "qdbus"):
                    if shutil.which(qdbus_cmd):
                        try:
                            # Match query directly
                            res = subprocess.run(
                                [qdbus_cmd, "--literal", "org.kde.KWin", "/WindowsRunner", "org.kde.krunner1.Match", clean_q],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=1.5
                            )
                            matches = re.findall(r"\"(0_\{[0-9a-fA-F\-]+\})\",\s*\"([^\"]*)\",\s*\"([^\"]*)\"", res.stdout)
                            # Filter out editor/host IDE windows so focus hits target desktop apps
                            extra_ignore = [
                                tok.strip().lower()
                                for tok in os.environ.get("FRIDAY_IGNORE_WINDOWS", "").split(",")
                                if tok.strip()
                            ]
                            ignore_titles = ("code - oss", "vscodium", *extra_ignore)

                            def is_ide_window(m_tuple):
                                t, a = m_tuple[1].lower(), m_tuple[2].lower()
                                return any(k in t for k in ignore_titles) or any(k in a for k in ("code",))

                            if matches:
                                non_ide = [m for m in matches if not is_ide_window(m)]
                                if non_ide:
                                    # Prioritize matches where app or title explicitly matches
                                    app_matched = [m for m in non_ide if clean_q.lower() in m[2].lower() or m[2].lower() in ("firefox", "spotify", "chrome")]
                                    matches = app_matched if app_matched else non_ide

                            if not matches:
                                # Fetch all open windows and match query against title or app name
                                res_all = subprocess.run(
                                    [qdbus_cmd, "--literal", "org.kde.KWin", "/WindowsRunner", "org.kde.krunner1.Match", ""],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=1.5
                                )
                                all_m = re.findall(r"\"(0_\{[0-9a-fA-F\-]+\})\",\s*\"([^\"]*)\",\s*\"([^\"]*)\"", res_all.stdout)
                                # Filter out assistant IDE windows from all open windows
                                all_m = [m for m in all_m if not is_ide_window(m)]
                                q_low = clean_q.lower()
                                matches = [m for m in all_m if q_low in m[1].lower() or q_low in m[2].lower()]
                                # If still no match and query suggests a web app or media, find any web browser
                                if not matches and any(k in q_low for k in ("spotify", "youtube", "discord", "teams", "whatsapp", "slack", "gmail", "mail", "music", "video", "web", "http")):
                                    browser_keys = ("firefox", "chrome", "chromium", "brave", "edge", "opera", "vivaldi")
                                    matches = [m for m in all_m if any(b in m[1].lower() or b in m[2].lower() for b in browser_keys)]

                            if matches:
                                target_id = matches[0][0]
                                target_title = matches[0][1]
                                run_res = subprocess.run(
                                    [qdbus_cmd, "org.kde.KWin", "/WindowsRunner", "org.kde.krunner1.Run", target_id, ""],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.5
                                )
                                if run_res.returncode == 0:
                                    self._last_focused_window = (target_id, target_title, time.monotonic())
                                    return True
                        except Exception:
                            pass

                # 2. X11 fallback: wmctrl
                if shutil.which("wmctrl"):
                    try:
                        res = subprocess.run(["wmctrl", "-a", clean_q], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.5)
                        if res.returncode == 0:
                            return True
                    except Exception:
                        pass

                # 3. X11 fallback: xdotool
                if shutil.which("xdotool"):
                    try:
                        res = subprocess.run(
                            ["xdotool", "search", "--name", clean_q, "windowactivate", "--sync"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.5
                        )
                        if res.returncode == 0:
                            return True
                    except Exception:
                        pass

            elif self.system == "Windows":
                # PowerShell AppActivate (escape embedded double quotes / backticks / $)
                safe_q = clean_q.replace("`", "``").replace('"', '`"').replace("$", "`$")
                ps_cmd = f'(New-Object -ComObject WScript.Shell).AppActivate("{safe_q}")'
                res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=2.0)
                if "True" in res.stdout:
                    return True

            elif self.system == "Darwin":
                # AppleScript activate
                safe_q = clean_q.replace("\\", "\\\\").replace('"', '\\"')
                script = f'tell application "{safe_q}" to activate'
                res = subprocess.run(["osascript", "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2.0)
                if res.returncode == 0:
                    return True

        except Exception:
            return False

        return False

    def get_active_window(self) -> Dict[str, Any]:
        """Returns details about the currently active window if detectable."""
        info = {"id": "", "window_id": "", "title": "Unknown", "left": 0, "top": 0, "width": 0, "height": 0}
        if self.is_headless():
            return info

        def _is_own_window(title_s: str) -> bool:
            low = str(title_s or "").strip().lower()
            return low in ("friday", "openfriday", "friday mode", "friday action hud", "friday pill") or low.startswith(("openfriday —", "openfriday -"))

        if self.system == "Linux":
            env = self._ensure_desktop_env()
            # 1a. Native Wayland/X11 active window tools (exact focus order + window_id)
            for tool_bin in ("kdotool", "xdotool"):
                if shutil.which(tool_bin):
                    try:
                        id_res = subprocess.run(
                            [tool_bin, "getactivewindow"],
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            text=True,
                            timeout=0.3,
                        )
                        win_id = (id_res.stdout or "").strip() if id_res.returncode == 0 else ""
                        name_res = subprocess.run(
                            [tool_bin, "getactivewindow", "getwindowname"],
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            text=True,
                            timeout=0.3,
                        )
                        title = (name_res.stdout or "").strip()
                        if name_res.returncode == 0 and title and not _is_own_window(title):
                            info["title"] = title
                            info["id"] = win_id
                            info["window_id"] = win_id
                            return info
                    except Exception:
                        pass

            # 1b. KDE Plasma 6 / 5 via KWin /WindowsRunner
            # Note: /WindowsRunner Match("") does NOT sort by active focus, so prefer
            # the window we most recently activated via focus_window() if still open.
            for qdbus_cmd in ("qdbus6", "qdbus"):
                if shutil.which(qdbus_cmd):
                    try:
                        res = subprocess.run(
                            [qdbus_cmd, "--literal", "org.kde.KWin", "/WindowsRunner", "org.kde.krunner1.Match", ""],
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            text=True,
                            timeout=1.0,
                        )
                        matches = re.findall(r"\"(0_\{[0-9a-fA-F\-]+\})\",\s*\"([^\"]*)\",\s*\"([^\"]*)\"", res.stdout or "")
                        if matches:
                            last = getattr(self, "_last_focused_window", None)
                            if last is not None and (time.monotonic() - last[2]) <= 60.0:
                                last_id, last_title = last[0], last[1]
                                by_id = next((m for m in matches if m[0] == last_id), None)
                                if by_id is not None:
                                    info["title"] = by_id[1]
                                    info["id"] = by_id[0]
                                    info["window_id"] = by_id[0]
                                    return info
                                by_title = next((m for m in matches if last_title and last_title.lower() in m[1].lower()), None)
                                if by_title is not None:
                                    info["title"] = by_title[1]
                                    info["id"] = by_title[0]
                                    info["window_id"] = by_title[0]
                                    return info
                            non_friday = [m for m in matches if not _is_own_window(m[1]) and "friday" not in m[2].lower()]
                            if non_friday:
                                info["title"] = non_friday[0][1]
                                info["id"] = non_friday[0][0]
                                info["window_id"] = non_friday[0][0]
                                return info
                            info["title"] = matches[0][1]
                            info["id"] = matches[0][0]
                            info["window_id"] = matches[0][0]
                            return info
                    except Exception:
                        pass

        # 2. Try pywinctl with safe import guarding against missing tkinter
        try:
            import sys
            from unittest.mock import MagicMock
            if "mouseinfo" not in sys.modules:
                sys.modules["mouseinfo"] = MagicMock()
            import pywinctl
            win = pywinctl.getActiveWindow()
            if win:
                return {
                    "title": getattr(win, "title", "Unknown"),
                    "left": getattr(win, "left", 0),
                    "top": getattr(win, "top", 0),
                    "width": getattr(win, "width", 0),
                    "height": getattr(win, "height", 0)
                }
        except Exception:
            pass

        return info

    def list_windows(self, query: str = "") -> List[Dict[str, str]]:
        """
        Read-only desktop window inspection helper.
        On Linux KDE, queries KWin /WindowsRunner via qdbus6/qdbus and returns
        matching [{"id": ..., "title": ..., "app": ...}]. Returns [] safely on failure/headless.
        """
        if self.system != "Linux":
            return []
        env = self._ensure_desktop_env()
        clean_q = str(query or "").strip()
        for qdbus_cmd in ("qdbus6", "qdbus"):
            if not shutil.which(qdbus_cmd):
                continue
            try:
                res = subprocess.run(
                    [qdbus_cmd, "--literal", "org.kde.KWin", "/WindowsRunner", "org.kde.krunner1.Match", clean_q],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=1.5,
                )
                if res.returncode != 0:
                    continue
                matches = re.findall(r"\"(0_\{[0-9a-fA-F\-]+\})\",\s*\"([^\"]*)\",\s*\"([^\"]*)\"", res.stdout or "")
                return [
                    {"id": m[0], "title": m[1], "app": m[2]}
                    for m in matches
                ]
            except Exception:
                continue
        return []

    @staticmethod
    def _mpris_service_priority(service: str) -> Tuple[int, str]:
        """Prioritizes Spotify and browser MPRIS services over generic players."""
        low = str(service or "").strip().lower()
        if "spotify" in low:
            return (0, low)
        if any(b in low for b in ("firefox", "chromium", "chrome", "brave", "plasma-browser-integration")):
            return (1, low)
        return (2, low)

    @staticmethod
    def _normalize_mpris_status(raw: str) -> str:
        low = str(raw or "").strip().lower()
        if "playing" in low:
            return "Playing"
        if "paused" in low:
            return "Paused"
        return "Stopped"

    def get_mpris_players(self) -> List[Dict[str, Any]]:
        """
        Read-only inspection of running MPRIS media players on Linux via qdbus6/qdbus
        (with playerctl fallback). Returns:
        [{"service": ..., "status": "Playing"|"Paused"|"Stopped", "title": ..., "artist": ..., "album": ...}]
        """
        if self.system != "Linux":
            return []
        env = self._ensure_desktop_env()
        players: List[Dict[str, Any]] = []

        for bus_tool in ("qdbus6", "qdbus"):
            if not shutil.which(bus_tool):
                continue
            try:
                list_res = subprocess.run(
                    [bus_tool],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=1.5,
                )
                if list_res.returncode != 0:
                    continue
                services = sorted(
                    {
                        line.strip()
                        for line in (list_res.stdout or "").splitlines()
                        if "org.mpris.MediaPlayer2." in line
                    },
                    key=self._mpris_service_priority,
                )
                for service in services:
                    status = "Stopped"
                    title = ""
                    artist = ""
                    album = ""
                    try:
                        st_res = subprocess.run(
                            [bus_tool, service, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.PlaybackStatus"],
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            text=True,
                            timeout=1.5,
                        )
                        if st_res.returncode == 0 and st_res.stdout:
                            status = self._normalize_mpris_status(st_res.stdout)
                    except Exception:
                        pass
                    try:
                        meta_res = subprocess.run(
                            [bus_tool, service, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.Metadata"],
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            text=True,
                            timeout=1.5,
                        )
                        if meta_res.returncode == 0 and meta_res.stdout:
                            for mline in meta_res.stdout.splitlines():
                                m = re.match(r"^\s*xesam:(title|artist|album)\s*:\s*(.*)$", mline.strip(), re.IGNORECASE)
                                if not m:
                                    continue
                                key = m.group(1).lower()
                                val = m.group(2).strip()
                                if key == "title":
                                    title = val
                                elif key == "artist":
                                    artist = val
                                elif key == "album":
                                    album = val
                    except Exception:
                        pass
                    players.append({
                        "service": service,
                        "status": status,
                        "title": title,
                        "artist": artist,
                        "album": album,
                    })
                if players:
                    return players
            except Exception:
                continue

        # Fallback: playerctl
        if shutil.which("playerctl"):
            try:
                p_list = subprocess.run(
                    ["playerctl", "-l"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=1.5,
                )
                if p_list.returncode == 0 and p_list.stdout:
                    names = sorted(
                        {ln.strip() for ln in p_list.stdout.splitlines() if ln.strip()},
                        key=self._mpris_service_priority,
                    )
                    for name in names:
                        service = name if name.startswith("org.mpris.MediaPlayer2.") else f"org.mpris.MediaPlayer2.{name}"
                        status = "Stopped"
                        title = ""
                        artist = ""
                        album = ""
                        try:
                            meta_res = subprocess.run(
                                ["playerctl", "-p", name, "metadata", "--format", "{{status}}\t{{title}}\t{{artist}}\t{{album}}"],
                                env=env,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL,
                                text=True,
                                timeout=1.5,
                            )
                            if meta_res.returncode == 0 and meta_res.stdout.strip():
                                parts = meta_res.stdout.rstrip("\r\n").split("\t")
                                status = self._normalize_mpris_status(parts[0] if len(parts) > 0 else "")
                                title = parts[1].strip() if len(parts) > 1 else ""
                                artist = parts[2].strip() if len(parts) > 2 else ""
                                album = parts[3].strip() if len(parts) > 3 else ""
                            else:
                                st_res = subprocess.run(
                                    ["playerctl", "-p", name, "status"],
                                    env=env,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL,
                                    text=True,
                                    timeout=1.5,
                                )
                                if st_res.returncode == 0 and st_res.stdout:
                                    status = self._normalize_mpris_status(st_res.stdout)
                        except Exception:
                            pass
                        players.append({
                            "service": service,
                            "status": status,
                            "title": title,
                            "artist": artist,
                            "album": album,
                        })
            except Exception:
                pass
        return players

    def _list_mpris_services(self, bus_tool: str, env: Dict[str, str]) -> List[str]:
        """Lists org.mpris.MediaPlayer2 services prioritized for Spotify/browser players."""
        out = subprocess.check_output([bus_tool], env=env, text=True, stderr=subprocess.DEVNULL, timeout=1.5)
        services = [line.strip() for line in out.splitlines() if "org.mpris.MediaPlayer2" in line]
        return sorted(dict.fromkeys(services), key=self._mpris_service_priority)

    def mpris_open_uri(self, uri: str, player: str = "spotify") -> bool:
        """Opens a media URI (e.g. 'spotify:search:speak%20now') in a running MPRIS player."""
        clean_uri = str(uri or "").strip()
        clean_player = str(player or "spotify").strip()
        if not clean_uri or self.system != "Linux":
            return False
        env = self._ensure_desktop_env()
        try:
            if shutil.which("playerctl"):
                cmd = ["playerctl", "-p", clean_player, "open", clean_uri] if clean_player else ["playerctl", "open", clean_uri]
                res = subprocess.run(
                    cmd,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=1.5,
                )
                if res.returncode == 0:
                    return True
        except Exception:
            pass
        try:
            for bus_tool in ("qdbus6", "qdbus"):
                if not shutil.which(bus_tool):
                    continue
                services = self._list_mpris_services(bus_tool, env)
                target_services = (
                    [s for s in services if clean_player.lower() in s.lower()]
                    if clean_player
                    else services
                )
                for service in target_services:
                    res = subprocess.run(
                        [bus_tool, service, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.OpenUri", clean_uri],
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=1.5,
                    )
                    if res.returncode == 0:
                        return True
        except Exception:
            pass
        try:
            if shutil.which("dbus-send"):
                dest = (
                    f"org.mpris.MediaPlayer2.{clean_player}"
                    if clean_player
                    else "org.mpris.MediaPlayer2.spotify"
                )
                res = subprocess.run(
                    [
                        "dbus-send",
                        "--print-reply",
                        f"--dest={dest}",
                        "/org/mpris/MediaPlayer2",
                        "org.mpris.MediaPlayer2.Player.OpenUri",
                        f"string:{clean_uri}",
                    ],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=1.5,
                )
                if res.returncode == 0:
                    return True
        except Exception:
            pass
        return False

    def find_spotify_desktop(self) -> Optional[List[str]]:
        """Detects a native or Flatpak Spotify desktop client launch command."""
        if self.system != "Linux":
            return None
        native = shutil.which("spotify")
        if native:
            return [native]
        flatpak = shutil.which("flatpak")
        if flatpak:
            try:
                res = subprocess.run(
                    [flatpak, "info", "com.spotify.Client"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=1.5,
                )
                if res.returncode == 0:
                    return [flatpak, "run", "com.spotify.Client"]
            except Exception:
                pass
        return None

    def play_media(self) -> bool:
        """Starts or resumes media playback across running players (preferring Spotify/browser) via MPRIS or playerctl."""
        env = self._ensure_desktop_env()
        try:
            for bus_tool in ("qdbus6", "qdbus"):
                if shutil.which(bus_tool):
                    services = self._list_mpris_services(bus_tool, env)
                    for service in services:
                        subprocess.run(
                            [bus_tool, service, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.Play"],
                            env=env,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=1.5,
                        )
                        st_res = subprocess.run(
                            [bus_tool, service, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.PlaybackStatus"],
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            text=True,
                            timeout=1.5,
                        )
                        if "Playing" not in (st_res.stdout or ""):
                            subprocess.run(
                                [bus_tool, service, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.PlayPause"],
                                env=env,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                timeout=1.5,
                            )
                        return True
        except Exception:
            pass
        try:
            if shutil.which("playerctl"):
                p_list = subprocess.run(
                    ["playerctl", "-l"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=1.5,
                )
                names = sorted(
                    {ln.strip() for ln in (p_list.stdout or "").splitlines() if ln.strip()},
                    key=self._mpris_service_priority,
                ) if p_list.returncode == 0 else []
                cmd = ["playerctl", "-p", names[0], "play"] if names else ["playerctl", "play"]
                res = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.5)
                if res.returncode == 0:
                    return True
        except Exception:
            pass
        return False

    def pause_media(self) -> bool:
        """Pauses media playback across running players (preferring Spotify/browser) via MPRIS or playerctl."""
        env = self._ensure_desktop_env()
        try:
            for bus_tool in ("qdbus6", "qdbus"):
                if shutil.which(bus_tool):
                    services = self._list_mpris_services(bus_tool, env)
                    for service in services:
                        subprocess.run(
                            [bus_tool, service, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.Pause"],
                            env=env,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=1.5,
                        )
                        return True
        except Exception:
            pass
        try:
            if shutil.which("playerctl"):
                p_list = subprocess.run(
                    ["playerctl", "-l"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=1.5,
                )
                names = sorted(
                    {ln.strip() for ln in (p_list.stdout or "").splitlines() if ln.strip()},
                    key=self._mpris_service_priority,
                ) if p_list.returncode == 0 else []
                cmd = ["playerctl", "-p", names[0], "pause"] if names else ["playerctl", "pause"]
                res = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.5)
                if res.returncode == 0:
                    return True
        except Exception:
            pass
        return False

    def play_pause_media(self) -> bool:
        """Toggles media playback across running players (preferring Spotify/browser) via MPRIS or playerctl."""
        env = self._ensure_desktop_env()
        try:
            for bus_tool in ("qdbus6", "qdbus"):
                if shutil.which(bus_tool):
                    services = self._list_mpris_services(bus_tool, env)
                    for service in services:
                        subprocess.run(
                            [bus_tool, service, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.PlayPause"],
                            env=env,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=1.5,
                        )
                        return True
        except Exception:
            pass
        try:
            if shutil.which("playerctl"):
                res = subprocess.run(["playerctl", "play-pause"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.5)
                if res.returncode == 0:
                    return True
        except Exception:
            pass
        return False

    def notify(self, title: str, message: str) -> None:
        """Sends a non-blocking desktop notification."""
        if self.is_headless():
            return
        try:
            if self.system == "Darwin":
                safe_msg = str(message or "").replace("\\", "\\\\").replace('"', '\\"')
                safe_title = str(title or "").replace("\\", "\\\\").replace('"', '\\"')
                script = f'display notification "{safe_msg}" with title "{safe_title}"'
                subprocess.run(["osascript", "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif self.system == "Linux":
                if shutil.which("notify-send"):
                    subprocess.run(["notify-send", title, message], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif self.system == "Windows":
                safe_t = str(title or "").replace("`", "``").replace('"', '`"').replace("$", "`$")
                safe_m = str(message or "").replace("`", "``").replace('"', '`"').replace("$", "`$")
                cmd = f'[reflection.assembly]::loadwithpartialname("System.Windows.Forms"); $notify = new-object system.windows.forms.notifyicon; $notify.icon = [system.drawing.systemicons]::information; $notify.visible = $true; $notify.showballoontip(0, "{safe_t}", "{safe_m}", [system.windows.forms.tooltipicon]::None)'
                subprocess.Popen(["powershell", "-NoProfile", "-Command", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

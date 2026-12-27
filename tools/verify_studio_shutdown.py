"""Offline Tk + .NET shutdown regression for Windows (local .NET SDK 8+).

Run python tools/verify_studio_shutdown.py OUTPUT with a new directory.
A hidden, isolated Windows desktop hosts each child. No input is sent to
the interactive desktop and there is no process search by name or title.
"""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CASES = ("pending", "hover", "leave", "dirty", "wm_close", "system_close", "state")


def private_desktop(name):
    user = ct.WinDLL("user32", use_last_error=True)
    kernel = ct.WinDLL("kernel32")
    user.GetThreadDesktop.argtypes = [wintypes.DWORD]
    user.GetThreadDesktop.restype = wintypes.HANDLE
    user.GetUserObjectInformationW.argtypes = [
        wintypes.HANDLE, ct.c_int, wintypes.LPWSTR, wintypes.DWORD, ct.c_void_p]
    buf = ct.create_unicode_buffer(256)
    handle = user.GetThreadDesktop(kernel.GetCurrentThreadId())
    if (not name.startswith("GNM_Offscreen_") or not handle or
            not user.GetUserObjectInformationW(handle, 2, buf, ct.sizeof(buf), None) or buf.value != name):
        raise RuntimeError("Private desktop missing. No UI was created.")
    user.GetParent.argtypes = [wintypes.HWND]
    user.GetParent.restype = wintypes.HWND
    user.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user.GetAncestor.restype = wintypes.HWND
    return user


def state_checks():
    sys.path.insert(0, str(ROOT / "tests"))
    import test_studio_shutdown
    import test_ui

    suite = unittest.defaultTestLoader.loadTestsFromModule(test_studio_shutdown)
    for case in ("test_abort_close_while_dirty_and_protect_body_window",
                 "test_save_failure_while_closing_keeps_unsaved_document_and_previous_snapshot",
                 "test_close_during_successful_save_waits_for_complete_snapshot",
                 "test_close_during_reentrant_prompt_respects_save_failure"):
        suite.addTest(test_ui.TestStudio(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise RuntimeError("Shutdown state checks failed or were skipped")
    return {"passed": result.testsRun}


def fixture(folder, name, scenario):
    user = private_desktop(name)
    # The Windows venv launcher redirects to another PID. The runner starts
    # the underlying executable directly and restores its local import paths.
    sys.path[:0] = json.loads(os.environ["GNM_SHUTDOWN_IMPORTS"])
    if scenario == "state":
        return state_checks()
    import tkinter as tk
    from desktop import app, workflow

    root = tk.Tk()
    root.withdraw()
    cfg = {**workflow.DEFAULTS, **{k: str(folder / k) for k in ("project", "model", "cache", "output")}}
    studio = app.Studio(root, api=object(), cfg=cfg)
    studio.has_unsaved = scenario == "dirty"
    # Only on the private desktop, fix the fixture's position in the enumeration
    # order so an unrelated system helper is never used as the target.
    root.attributes("-topmost", True)
    started = time.monotonic()
    record = {"callbacks": [], "errors": [], "modal_checked": False}

    def now():
        return round(1000 * (time.monotonic() - started))

    def failure(typ, _error, tb):
        while tb.tb_next:
            tb = tb.tb_next
        record["errors"].append([typ.__name__, tb.tb_frame.f_code.co_name, tb.tb_lineno])
        root.after_idle(root.destroy)

    def closed():
        studio.close()
        record["callbacks"].append({"at_ms": now(), "closing": studio.closing,
                                    "dirty": studio.has_unsaved})

    def hints(window):
        return [w for w in window.winfo_children() if w.winfo_class() == "GnmTooltip"]

    def ready():
        root.lift()
        root_handle = user.GetParent(root.winfo_id())
        (folder / "root").write_text(str(root_handle), encoding="ascii")
        (folder / "ready").touch()
        wait_trigger()

    def wait_trigger():
        if (folder / "trigger").is_file():
            if scenario == "leave":
                check_modal()
            else:
                enter()
        else:
            root.after(15, wait_trigger)

    def check_modal():
        dialog = tk.Toplevel(root)
        dialog.transient(root)
        dialog.geometry("380x210")
        widget = tk.Label(dialog, text="Hover")
        widget.pack(side="bottom")
        app.ui.tooltip(widget, "Modal hint")
        dialog.deiconify()
        deadline = time.monotonic() + 4

        def hover_modal():
            if not widget.winfo_ismapped():
                if time.monotonic() < deadline:
                    root.after(40, hover_modal)
                    return
                raise RuntimeError("Modal control did not map")
            dialog.grab_set()
            widget.event_generate("<Enter>", x=2, y=2)
            root.after(850, inspect)

        def inspect():
            hint, = hints(dialog)
            if (not hint.winfo_ismapped() or hint.winfo_toplevel() is not dialog or
                    root.grab_current() is not dialog or hints(root)):
                raise RuntimeError("A hint escaped its modal dialog")
            hint.destroy()
            widget.event_generate("<Leave>")
            dialog.destroy()
            record["modal_checked"] = True
            root.after(150, enter)

        root.after(200, hover_modal)

    def enter():
        record["hover_ms"] = now()
        studio.status_widget.event_generate("<Enter>", x=3, y=3)
        root.after(120 if scenario == "pending" else 2000 if scenario == "hover" else 900, inspect_hint)

    def inspect_hint():
        items = hints(root)
        record["observed_after_ms"] = now() - record["hover_ms"]
        record["visible_hint"] = bool(items)
        if len(items) != int(scenario != "pending"):
            raise RuntimeError("Unexpected number of window hints")
        if items:
            tip = items[0]
            inside = (tip.winfo_x() >= 0 and tip.winfo_y() >= 0 and
                      tip.winfo_x() + tip.winfo_width() <= root.winfo_width() and
                      tip.winfo_y() + tip.winfo_height() <= root.winfo_height())
            parent = user.GetParent(root.winfo_id())
            record["child_in_root"] = (inside and bool(tip.winfo_ismapped()) and
                                       user.GetAncestor(tip.winfo_id(), 2) == parent)
            if not record["child_in_root"]:
                raise RuntimeError("Hint has a separate top-level window or lies outside its root")
            if scenario == "leave":
                studio.status_widget.event_generate("<Leave>")
                if hints(root):
                    raise RuntimeError("Hint did not disappear")
                root.lift()  # Restore our own test root after the modal was removed.
        (folder / "shown").touch()

    def watchdog():
        if (folder / "stop").is_file() or now() > 63000:
            record["errors"].append("Watchdog")
            root.destroy()
        else:
            root.after(200, watchdog)

    root.report_callback_exception = failure
    root.protocol("WM_DELETE_WINDOW", closed)
    root.after(200, ready)
    root.after(200, watchdog)
    with patch.object(app.messagebox, "askyesnocancel", side_effect=[None, False]) as prompts:
        root.deiconify()
        root.mainloop()
        record["prompts"] = prompts.call_count
    record["ended_ms"] = now()
    return record


def compile_probe(directory, env):
    exe = shutil.which("dotnet")
    if not exe:
        raise RuntimeError("Install a local .NET SDK 8 or later before running this test")
    home = Path(exe).resolve().parent
    for sdk in sorted((home / "sdk").glob("*"), key=lambda p: int(p.name.split(".")[0])
                      if p.name.split(".")[0].isdigit() else 0, reverse=True):
        major = sdk.name.split(".")[0]
        if not major.isdigit() or int(major) < 8:
            continue
        compiler = sdk / "Roslyn/bincore/csc.dll"
        refs = sorted((home / "packs/Microsoft.NETCore.App.Ref").glob(f"{major}.*.*/ref/net{major}.0"))
        runtimes = sorted((home / "shared/Microsoft.NETCore.App").glob(f"{major}.*.*"))
        if compiler.is_file() and refs and runtimes:
            break
    else:
        raise RuntimeError("No matching local SDK, runtime and targeting pack")
    dll = directory / "ShutdownProbe.dll"
    command = [exe, str(compiler), "-nologo", "-target:exe", "-out:" + str(dll),
               *["-r:" + str(f) for f in refs[-1].glob("*.dll")],
               str(Path(__file__).with_name("shutdown_probe.cs"))]
    subprocess.run(command, cwd=directory, env=env, check=True, timeout=60, creationflags=subprocess.CREATE_NO_WINDOW)
    config = {"runtimeOptions": {"tfm": f"net{major}.0",
                                "framework": {"name": "Microsoft.NETCore.App", "version": runtimes[-1].name}}}
    dll.with_suffix(".runtimeconfig.json").write_text(json.dumps(config), encoding="ascii")
    return [exe, str(dll)]


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1", DOTNET_CLI_HOME=str(output),
               DOTNET_SKIP_FIRST_TIME_EXPERIENCE="1", DOTNET_GENERATE_ASPNET_CERTIFICATE="false",
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", OTEL_SDK_DISABLED="true",
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", TMP=str(output), TEMP=str(output), TMPDIR=str(output),
               GNM_SHUTDOWN_IMPORTS=json.dumps([str(ROOT), *sys.path]))
    cmd = compile_probe(output, env)
    report = {}
    for case in CASES:
        folder = output / case
        folder.mkdir()
        test = cmd + [sys._base_executable, str(Path(__file__).resolve()), str(folder), case]
        process = subprocess.run(test, cwd=folder, env=env, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
        if process.returncode:
            log = folder / "diagnostic.txt"
            reason = log.read_text("utf8") if log.is_file() else "no diagnostic"
            raise RuntimeError(f"Shutdown fixture failed: {case} ({reason})")
        data = {k: json.loads((folder / (k + ".json")).read_text("utf8")) for k in ("controller", "fixture")}
        control, events = data["controller"], data["fixture"]
        valid = control["isolated"] and control["exit_code"] == 0
        if case != "state":
            expected = [False, True] if case == "dirty" else [True]
            valid = (valid and not events["errors"] and
                     all(row["matched_root"] and row["signal"] for row in control["attempts"]) and
                     [row["exited"] for row in control["attempts"]] == expected and
                     [row["closing"] for row in events["callbacks"]] == expected and
                     events["prompts"] == (2 if case == "dirty" else 0) and
                     (case != "leave" or events["modal_checked"]))
        report[case] = data
        (output / "shutdown.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        if not valid:
            raise RuntimeError(f"Incorrect shutdown outcome: {case}")
        print(case, "passed", flush=True)


if __name__ == "__main__":
    if os.name != "nt":
        raise SystemExit("Requires Windows")
    if sys.argv[1:2] == ["--fixture"]:
        path = Path(sys.argv[2])
        with patch("urllib.request.urlopen", side_effect=AssertionError("No network in shutdown test")):
            result = fixture(path, sys.argv[3], sys.argv[4])
        (path / "fixture.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("output", type=Path)
        run(parser.parse_args().output.resolve())

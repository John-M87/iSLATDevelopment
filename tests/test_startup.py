"""iSLAT starts with the spectrum file dialog while the rest of iSLAT is imported in the background.

* iSLAT.startup (and what it uses before the dialog: the FileHandling paths
  and the tkinter-only file dialog) imports no numpy, pandas or matplotlib,
  so the dialog can open at once.
* startup.main starts the heavy imports on a background thread, then shows
  the dialog unless a default spectrum is configured, waits for the imports
  and runs iSLAT with the chosen file.  Cancelling the dialog exits without
  building iSLAT.  BackgroundImports re-raises an import error on the main
  thread.
* The dialog's hidden Tk root is handed to iSLAT and becomes the main window,
  so no second Tk root is created.
* After the imports, the same thread fills matplotlib's font caches, so the
  first draw searches no fonts, and loads PyObjC for the Retina plots (macOS).
  The dialog brings the app to the front without PyObjC.
* The chosen file is loaded like a file picked in iSLAT's own dialog: it
  wins over the configured default and counts as chosen by the user (a new
  primary spectrum clears the sample).
* Windows DPI awareness is set once, before the first window; DisplayConfig
  uses the same function.
"""
import json
import os
import subprocess
import sys
import threading

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_startup_and_the_dialog_need_no_heavy_modules():
    code = (
        "import sys; import iSLAT.startup; "
        "from iSLAT.Modules.FileHandling import example_data_folder_path; "
        "from iSLAT.Modules.FileHandling.file_dialogs import file_selector; "
        "print(sorted(m for m in ('numpy', 'pandas', 'matplotlib', 'iSLAT.iSLATClass', 'iSLAT.Modules.GUI') "
        "if m in sys.modules))"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
@pytest.fixture
def launch(monkeypatch):
    """startup.main with the imports, dialog, settings and iSLAT replaced by recorders."""
    import iSLAT.iSLATClass as islat_module
    import iSLAT.startup as startup
    events = []
    state = {"default": None, "picked": "C:/data/spectrum.csv", "apps": []}

    class RecordingImports:
        def __init__(self, warm_up=None):
            state["warm_up"] = warm_up

        def start(self):
            events.append("imports started")
            return self

        def wait(self):
            events.append("imports waited for")

    def file_selector(title=None, initialdir=None, **kwargs):
        events.append("dialog")
        state["dialog_title"] = title
        return state["picked"]

    class RecordingRoot:
        def destroy(self):
            events.append("root destroyed")

    def hidden_tk_root():
        events.append("root")
        state["root"] = RecordingRoot()
        return state["root"]

    class RecordingApp:
        def __init__(self):
            events.append("iSLAT built")
            state["apps"].append(self)

        def run(self, **kwargs):
            events.append("run")
            self.run_kwargs = kwargs

    import iSLAT.Modules.FileHandling.file_dialogs as file_dialogs
    monkeypatch.setattr(startup, "BackgroundImports", RecordingImports)
    monkeypatch.setattr(startup, "configured_default_spectrum", lambda: state["default"])
    monkeypatch.setattr(startup, "enable_windows_dpi_awareness", lambda: events.append("dpi"))
    monkeypatch.setattr(startup, "hidden_tk_root", hidden_tk_root)
    monkeypatch.setattr(file_dialogs, "file_selector", file_selector)
    monkeypatch.setattr(islat_module, "iSLAT", RecordingApp)
    state["events"] = events
    return startup, state


def test_dialog_opens_while_importing_then_runs_with_the_chosen_file(launch):
    startup, state = launch
    startup.main()
    assert state["events"] == ["dpi", "imports started", "root", "dialog", "imports waited for", "iSLAT built", "run"]
    assert state["dialog_title"] == startup.SPECTRUM_DIALOG_TITLE
    assert state["apps"][0].run_kwargs == {"spectrum_file": state["picked"], "show_banner": False,
                                           "tk_root": state["root"]}
    assert state["warm_up"] is startup.warm_up_startup


def test_no_dialog_with_a_default_spectrum_but_the_startup_root(launch):
    startup, state = launch
    state["default"] = "C:/data/default.csv"
    startup.main()
    assert state["events"] == ["dpi", "imports started", "root", "imports waited for", "iSLAT built", "run"]
    assert state["apps"][0].run_kwargs == {"spectrum_file": None, "show_banner": False,
                                           "tk_root": state["root"]}


def test_cancelling_the_dialog_exits(launch):
    startup, state = launch
    state["picked"] = ""
    with pytest.raises(SystemExit) as exit_info:
        startup.main()
    assert exit_info.value.code == 0
    assert state["events"] == ["dpi", "imports started", "root", "dialog", "root destroyed"]


# ----------------------------------------------------------------------
# BackgroundImports
# ----------------------------------------------------------------------
@pytest.fixture
def module_dir(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    for name in [m for m in sys.modules if m.startswith("islat_startup_probe")]:
        del sys.modules[name]


def test_imports_on_another_thread(module_dir):
    from iSLAT.startup import BackgroundImports
    (module_dir / "islat_startup_probe_ok.py").write_text(
        "import threading\nTHREAD = threading.current_thread()\n")
    imports = BackgroundImports(["islat_startup_probe_ok"]).start()
    imports.wait()
    module = sys.modules["islat_startup_probe_ok"]
    assert module.THREAD is not threading.main_thread()


def test_an_import_error_is_raised_by_wait(module_dir):
    from iSLAT.startup import BackgroundImports
    (module_dir / "islat_startup_probe_bad.py").write_text("raise ValueError('broken module')\n")
    imports = BackgroundImports(["islat_startup_probe_bad"]).start()
    with pytest.raises(ValueError, match="broken module"):
        imports.wait()


def test_warm_up_runs_on_the_import_thread_after_the_imports(module_dir):
    from iSLAT.startup import BackgroundImports
    (module_dir / "islat_startup_probe_ok.py").write_text("")
    seen = []

    def warm_up():
        seen.append(("islat_startup_probe_ok" in sys.modules, threading.current_thread()))

    BackgroundImports(["islat_startup_probe_ok"], warm_up=warm_up).start().wait()
    assert len(seen) == 1
    imported, thread = seen[0]
    assert imported
    assert thread is not threading.main_thread()


def test_warm_up_is_skipped_after_an_import_error(module_dir):
    from iSLAT.startup import BackgroundImports
    (module_dir / "islat_startup_probe_bad.py").write_text("raise ValueError('broken module')\n")
    seen = []
    imports = BackgroundImports(["islat_startup_probe_bad"], warm_up=lambda: seen.append(1)).start()
    with pytest.raises(ValueError):
        imports.wait()
    assert seen == []


def test_a_failing_warm_up_is_ignored(module_dir):
    from iSLAT.startup import BackgroundImports
    (module_dir / "islat_startup_probe_ok.py").write_text("")

    def warm_up():
        raise RuntimeError("no fonts")

    BackgroundImports(["islat_startup_probe_ok"], warm_up=warm_up).start().wait()


# ----------------------------------------------------------------------
# warm_text_rendering
# ----------------------------------------------------------------------
_FIRST_DRAW_FONT_SEARCHES = (
    "import sys, threading\n"
    "import matplotlib\n"
    "matplotlib.use('Agg')\n"
    "import iSLAT.Modules.Plotting\n"
    "from matplotlib import font_manager\n"
    "from matplotlib.backends.backend_agg import FigureCanvasAgg\n"
    "from matplotlib.figure import Figure\n"
    "from iSLAT.startup import warm_text_rendering\n"
    "if sys.argv[1] == 'warm':\n"
    "    t = threading.Thread(target=warm_text_rendering); t.start(); t.join()\n"
    "searches = font_manager.FontManager._findfont_cached.cache_info().misses\n"
    "fig = Figure()\n"
    "ax = fig.add_subplot()\n"
    "ax.plot([0, 1], [0, 1], label='H$_2$O hot v0')\n"
    "ax.set_title('Population diagram')\n"
    "ax.set_xlabel('$E_{u}$ (K)')\n"
    "ax.legend()\n"
    "FigureCanvasAgg(fig).draw()\n"
    "print(font_manager.FontManager._findfont_cached.cache_info().misses - searches)\n"
)


def _font_searches_in_first_draw(mode):
    result = subprocess.run([sys.executable, "-c", _FIRST_DRAW_FONT_SEARCHES, mode],
                            cwd=REPO, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return int(result.stdout.strip().splitlines()[-1])


def test_warm_up_leaves_no_font_searches_for_the_first_draw():
    assert _font_searches_in_first_draw("cold") > 10
    assert _font_searches_in_first_draw("warm") == 0


def test_startup_warm_up_runs_every_step_even_after_a_failing_one(monkeypatch):
    import iSLAT.startup as startup
    ran = []

    def failing():
        ran.append("text")
        raise RuntimeError("no fonts")

    monkeypatch.setattr(startup, "warm_text_rendering", failing)
    monkeypatch.setattr(startup, "warm_retina_display", lambda: ran.append("retina"))
    startup.warm_up_startup()
    assert ran == ["text", "retina"]


def _run_snippet(code):
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


@pytest.mark.skipif(sys.platform != "darwin", reason="Retina plots are macOS only")
def test_retina_warm_up_loads_pyobjc_on_the_import_thread():
    pytest.importorskip("AppKit")
    assert _run_snippet(
        "import sys, threading, tkinter\n"
        "from iSLAT.startup import warm_retina_display\n"
        "t = threading.Thread(target=warm_retina_display); t.start(); t.join()\n"
        "from iSLAT.Modules.Plotting.RetinaDisplay import _native\n"
        "print('AppKit' in sys.modules, _native.cache_info().currsize == 1, _native() is not None)\n"
    ) == "True True True"


# ----------------------------------------------------------------------
# Bringing the app to the front for the dialog (macOS)
# ----------------------------------------------------------------------
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
def test_activation_does_not_import_pyobjc():
    assert _run_snippet(
        "import sys, tkinter\n"
        "root = tkinter.Tk(); root.withdraw()\n"
        "from iSLAT.Modules.FileHandling.file_dialogs import activate_macos_app\n"
        "activate_macos_app()\n"
        "print('AppKit' in sys.modules or 'objc' in sys.modules)\n"
        "root.destroy()\n"
    ) == "False"


def test_dialog_falls_back_to_osascript_when_activation_fails(monkeypatch):
    import iSLAT.Modules.FileHandling.file_dialogs as file_dialogs
    launched = []

    def failing():
        raise OSError("no Objective-C runtime")

    monkeypatch.setattr(file_dialogs.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(file_dialogs, "activate_macos_app", failing)
    monkeypatch.setattr(file_dialogs.tk, "_default_root", object())  # no temporary root
    monkeypatch.setattr(file_dialogs.filedialog, "askopenfilename", lambda **kw: "C:/data/x.csv")
    monkeypatch.setattr("subprocess.Popen", lambda args, **kw: launched.append(args[0]))
    assert file_dialogs.file_selector(title="T", initialdir="C:/data") == "C:/data/x.csv"
    assert launched == ["osascript"]


# ----------------------------------------------------------------------
# configured_default_spectrum
# ----------------------------------------------------------------------
@pytest.fixture
def settings_folder(tmp_path, monkeypatch):
    import iSLAT.Modules.FileHandling as file_handling
    monkeypatch.setattr(file_handling, "user_configuration_file_path", tmp_path)
    return tmp_path


def _write(folder, name, settings):
    (folder / name).write_text(json.dumps(settings))


@pytest.mark.parametrize("settings, expected", [
    ({"default_spectra_file_to_load": None}, None),
    ({"default_spectra_file_to_load": "C:/data/a.csv"}, "C:/data/a.csv"),
    ({}, None),
], ids=["null", "set", "missing"])
def test_default_spectrum_from_the_user_settings(settings_folder, settings, expected):
    from iSLAT.startup import configured_default_spectrum
    _write(settings_folder, "UserSettings.json", settings)
    _write(settings_folder, "DefaultUserSettings.json", {"default_spectra_file_to_load": "C:/data/other.csv"})
    assert configured_default_spectrum() == expected


def test_default_spectrum_from_the_defaults_without_a_user_file(settings_folder):
    from iSLAT.startup import configured_default_spectrum
    _write(settings_folder, "DefaultUserSettings.json", {"default_spectra_file_to_load": "C:/data/b.csv"})
    assert configured_default_spectrum() == "C:/data/b.csv"


def test_unreadable_settings_mean_no_default(settings_folder):
    from iSLAT.startup import configured_default_spectrum
    (settings_folder / "UserSettings.json").write_text("{not json")
    assert configured_default_spectrum() is None


# ----------------------------------------------------------------------
# iSLAT.run / load_spectrum with the chosen file
# ----------------------------------------------------------------------
@pytest.fixture
def example_spectrum():
    from iSLAT.Modules.FileHandling import example_data_folder_path
    path = os.path.join(example_data_folder_path, "CITau_MIRI_Banzatti+2023b.csv")
    if not os.path.exists(path):
        pytest.skip("example spectrum not available")
    return path


@pytest.fixture
def app(monkeypatch):
    """An iSLAT whose molecule loading and sample saving are stubbed (nothing is written)."""
    from iSLAT.iSLATClass import iSLAT
    app = iSLAT()
    app._user_settings = {"theme": {}, "default_spectra_file_to_load": "C:/does/not/exist.csv"}
    saves = []
    monkeypatch.setattr(app, "_initialize_molecules_for_spectrum", lambda: None)
    monkeypatch.setattr(app, "save_sample_state", lambda: saves.append(1))
    app.sample_saves = saves
    return app


def test_chosen_file_wins_over_the_default_and_counts_as_chosen_by_the_user(app, example_spectrum):
    app.sample_spectra = ["C:/data/old_sample_member.csv"]
    assert app.load_spectrum(selected_file=example_spectrum)
    assert app.loaded_spectrum_file == example_spectrum
    assert app.sample_spectra == [] and app.sample_saves == [1]


def test_run_loads_the_chosen_file(app, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(app, "check_HITRAN", lambda: calls.append("check_HITRAN"))
    monkeypatch.setattr(app, "load_spectrum", lambda **kwargs: calls.append(("load_spectrum", kwargs)) or True)
    monkeypatch.setattr(app, "init_gui", lambda **kwargs: calls.append(("init_gui", kwargs)))
    app._user_settings["restore_sample_on_startup"] = False
    root = object()
    app.run(spectrum_file="C:/data/picked.csv", show_banner=False, tk_root=root)
    assert calls == ["check_HITRAN", ("load_spectrum", {"selected_file": "C:/data/picked.csv"}),
                     ("init_gui", {"tk_root": root})]
    assert "iSLAT" not in capsys.readouterr().out

    calls.clear()
    app.run()
    assert calls[1] == ("load_spectrum", {"selected_file": None})
    assert "Please select a spectrum file to load." in capsys.readouterr().out


def test_gui_file_selector_uses_the_light_dialog(monkeypatch):
    import iSLAT.Modules.FileHandling.file_dialogs as file_dialogs
    from iSLAT.Modules.GUI.GUI import GUI
    asked = []

    def file_selector(**kwargs):
        asked.append(kwargs)
        return "C:/data/x.csv"

    monkeypatch.setattr(file_dialogs, "file_selector", file_selector)
    assert GUI.file_selector(title="T", initialdir="C:/data", allow_multiple=False) == "C:/data/x.csv"
    assert asked == [dict(title="T", filetypes=None, initialdir="C:/data", use_abspath=True, allow_multiple=False)]


# ----------------------------------------------------------------------
# The dialog's Tk root becomes the main window
# ----------------------------------------------------------------------
def test_init_gui_hands_the_root_to_the_gui(monkeypatch):
    import iSLAT.Modules.GUI as gui_package
    from iSLAT.iSLATClass import iSLAT
    built = []

    class RecordingGUI:
        @staticmethod
        def start_model_calculation(islat_class):
            return None

        def __init__(self, **kwargs):
            built.append(kwargs)

        def start(self, display_spectrum_async=True):
            pass

    monkeypatch.setattr(gui_package, "GUI", RecordingGUI)
    app = iSLAT()
    app._user_settings = {"theme": {}}
    root = object()
    app.init_gui(tk_root=root)
    assert built[0]["root"] is root and built[0]["master"] is None


@pytest.fixture
def gui_settings(tmp_path):
    import shutil

    import iSLAT.Modules.FileHandling.iSLATFileHandling as ifh
    from iSLAT.Modules.FileHandling import user_configuration_file_path
    shutil.copy(user_configuration_file_path / "DefaultUserSettings.json", tmp_path / "UserSettings.json")
    return ifh.load_user_settings(file_path=tmp_path, file_name="UserSettings.json")


def test_gui_uses_and_shows_the_given_root(gui_settings, monkeypatch):
    import tkinter as tk

    from iSLAT.Modules.GUI.GUI import GUI
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display not available (headless environment)")
    root.withdraw()
    root.attributes("-alpha", 0.0)  # shown by the GUI, but invisible during the test
    monkeypatch.setattr(GUI, "_set_window_icon", lambda self, window: None)
    roots = []
    original_init = tk.Tk.__init__

    def counting(self, *args, **kwargs):
        roots.append(self)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(tk.Tk, "__init__", counting)
    try:
        gui = GUI(master=None, molecule_data=None, wave_data=None, flux_data=None,
                  config=gui_settings, islat_class_ref=None, root=root)
        assert gui.master is root
        assert roots == []
        assert root.wm_state() == "normal"
        assert root.title().startswith("iSLAT")
    finally:
        root.destroy()


# ----------------------------------------------------------------------
# DPI awareness
# ----------------------------------------------------------------------
@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPI awareness")
def test_dpi_awareness_is_set_once(monkeypatch):
    import ctypes
    from types import SimpleNamespace

    import iSLAT.startup as startup
    calls = []
    fake = SimpleNamespace(shcore=SimpleNamespace(SetProcessDpiAwareness=lambda value: calls.append(value)),
                           user32=SimpleNamespace(SetProcessDPIAware=lambda: calls.append("system")))
    monkeypatch.setattr(ctypes, "windll", fake)
    monkeypatch.setattr(startup, "_dpi_awareness_done", False)
    startup.enable_windows_dpi_awareness()
    startup.enable_windows_dpi_awareness()
    assert calls == [2]


def test_display_config_uses_the_startup_dpi_awareness():
    import inspect

    from iSLAT.Modules.GUI import DisplayConfig
    assert "enable_windows_dpi_awareness()" in inspect.getsource(DisplayConfig._detect_windows_scale_factor)

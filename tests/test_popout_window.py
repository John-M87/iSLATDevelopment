"""PopoutWindow: one window per key, raised when opened again; screen placement helpers."""

import pytest

from iSLAT.Modules.GUI.PopoutWindow import FigureExportMixin, PopoutWindow, center_on_screen, fit_to_screen


@pytest.fixture
def tk_root():
    import tkinter as tk
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display not available (headless environment)")
    root.withdraw()
    yield root
    root.destroy()


class _Window(PopoutWindow):
    def __init__(self, parent, islat, label="a"):
        super().__init__(parent, f"Window {label}", resizable=False)
        self.label = label
        self.reopened = 0
        self.withdraw()

    def _reopen(self, parent, islat, label="a"):
        self.reopened += 1
        return label == self.label


class _Other(PopoutWindow):
    def __init__(self, parent, islat):
        super().__init__(parent, "Other")
        self.withdraw()


@pytest.fixture
def islat():
    yield object()
    for cls in (_Window, _Other):
        for win in list(cls._instances.values()):
            win._on_close()


class TestRegistry:
    def test_open_twice_raises_the_same_window(self, tk_root, islat):
        first = _Window.open(tk_root, islat)
        assert _Window.open(tk_root, islat) is first
        assert first.reopened == 1
        assert first.title() == "Window a" and first.resizable() == (False, False)

    def test_one_window_per_islat(self, tk_root, islat):
        other_islat = object()
        a, b = _Window.open(tk_root, islat), _Window.open(tk_root, other_islat)
        assert a is not b
        assert set(_Window._instances) == {id(islat), id(other_islat)}

    def test_each_subclass_has_its_own_registry(self, tk_root, islat):
        win, other = _Window.open(tk_root, islat), _Other.open(tk_root, islat)
        assert _Window._instances == {id(islat): win}
        assert _Other._instances == {id(islat): other}
        assert PopoutWindow._instances == {}

    def test_close_unregisters_and_destroys(self, tk_root, islat):
        win = _Window.open(tk_root, islat)
        win._on_close()
        assert id(islat) not in _Window._instances
        assert not win.winfo_exists()
        assert _Window.open(tk_root, islat) is not win

    def test_a_destroyed_window_is_replaced(self, tk_root, islat):
        win = _Window.open(tk_root, islat)
        win.destroy()  # closed without _on_close
        assert _Window.open(tk_root, islat) is not win

    def test_declined_reopen_opens_a_new_window_and_old_close_keeps_it(self, tk_root, islat):
        old = _Window.open(tk_root, islat, "a")
        new = _Window.open(tk_root, islat, "b")
        assert new is not old and _Window._instances[id(islat)] is new
        old._on_close()
        assert _Window._instances[id(islat)] is new

    def test_window_made_directly_is_not_registered(self, tk_root, islat):
        win = _Window(tk_root, islat)
        win._on_close()
        assert _Window._instances == {}


class TestPlacement:
    def test_fit_to_screen(self, tk_root, monkeypatch):
        import tkinter as tk
        win = tk.Toplevel(tk_root)
        win.withdraw()
        calls = []
        monkeypatch.setattr(win, "winfo_screenwidth", lambda: 2000)
        monkeypatch.setattr(win, "winfo_screenheight", lambda: 1000)
        monkeypatch.setattr(win, "geometry", lambda g: calls.append(g))
        fit_to_screen(win, max_size=(760, 780), screen_fraction=(0.55, 0.85), minsize=(560, 500))
        assert calls == ["760x780+620+110"]
        assert win.minsize() == (560, 500)
        win.destroy()

    def test_center_never_goes_off_screen(self, tk_root, monkeypatch):
        import tkinter as tk
        win = tk.Toplevel(tk_root)
        win.withdraw()
        calls = []
        monkeypatch.setattr(win, "winfo_screenwidth", lambda: 800)
        monkeypatch.setattr(win, "winfo_screenheight", lambda: 600)
        monkeypatch.setattr(win, "winfo_width", lambda: 1000)
        monkeypatch.setattr(win, "winfo_height", lambda: 200)
        monkeypatch.setattr(win, "geometry", lambda g: calls.append(g))
        center_on_screen(win)
        assert calls == ["+0+200"]
        win.destroy()


class TestFigureExport:
    class _Host(FigureExportMixin):
        def __init__(self, fig):
            self._fig = fig
            self.messages = []

        def _default_figure_name(self):
            return "my fig"

        def _figure_message(self, text, *, error, title):
            self.messages.append((error, title, text))

    def test_save(self, tmp_path):
        from matplotlib.figure import Figure
        host = self._Host(Figure())
        path = tmp_path / "out.png"
        assert host.save_figure(str(path)) == str(path)
        assert path.read_bytes()[:4] == b"\x89PNG"
        assert host.messages == [(False, "Save Complete", f"Figure saved to: {path}")]

    def test_save_failure_is_reported(self, tmp_path):
        class _Broken:
            def savefig(self, *a, **k):
                raise OSError("disk full")
        host = self._Host(_Broken())
        assert host.save_figure(str(tmp_path / "x.pdf")) is None
        assert host.messages == [(True, "Save Error", "Could not save figure: disk full")]

    def test_nothing_to_save_or_copy(self):
        host = self._Host(None)
        assert host.save_figure("x.pdf") is None
        assert host.copy_figure_to_clipboard() is False
        assert host.messages == []

    def test_copy(self, monkeypatch):
        import iSLAT.Modules.Plotting.FigureClipboard as fc
        copied = []
        monkeypatch.setattr(fc, "copy_figure_to_clipboard", lambda fig, **k: copied.append(fig))
        host = self._Host(object())
        assert host.copy_figure_to_clipboard() is True
        assert copied == [host._fig]
        assert host.messages == [(False, "Copy Complete", "Figure copied to the clipboard.")]

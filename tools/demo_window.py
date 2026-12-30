"""Resizable OpenCV windows that keep the picture's ratio (tools/asl/live_demo.py)."""
import cv2


def dpi_aware():
    """Use real screen pixels on Windows (no blurry 125%/150% scaling); call before the window is made."""
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


class AspectLock:
    """Keep the window's own frame at the picture's aspect ratio while the user drags its edges (Windows only).
    WINDOW_KEEPRATIO alone only letterboxes the picture inside a freely sized window. This hooks the Win32
    WM_SIZING message and corrects the rectangle being dragged, so there are no empty bars. Does nothing elsewhere.
    min_w: the picture cannot be dragged narrower than this (px). on_size: called whenever the window size changed;
    Windows does not return from cv2.waitKey while an edge is held, so this is the only way to redraw during a drag."""
    WM_SIZE, WM_SIZING = 0x0005, 0x0214
    LEFT, RIGHT, TOP, TOPLEFT, TOPRIGHT, BOTTOM, BOTTOMLEFT, BOTTOMRIGHT = range(1, 9)

    def __init__(self, win):
        self.ratio, self.proc, self.old = None, None, None      # ratio = width / height of the picture
        self.min_w, self.on_size = 1, None
        try:
            import ctypes
            from ctypes import wintypes
            u = ctypes.windll.user32
        except (ImportError, AttributeError, OSError):
            return
        hwnd = u.FindWindowW(None, win)
        if not hwnd:
            return
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        u.SetWindowLongPtrW.restype = ctypes.c_void_p
        u.SetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_void_p)
        u.CallWindowProcW.restype = LRESULT
        u.CallWindowProcW.argtypes = (ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

        def proc(h, msg, wp, lp):
            if msg == self.WM_SIZING and self.ratio:
                self._fix(u, h, wp, ctypes.cast(lp, ctypes.POINTER(wintypes.RECT)).contents)
                return 1
            result = u.CallWindowProcW(self.old, h, msg, wp, lp)
            if msg == self.WM_SIZE and self.on_size:
                self.on_size()
            return result

        self.proc = WNDPROC(proc)                               # kept on self so it is not garbage collected
        self.old = u.SetWindowLongPtrW(hwnd, -4, ctypes.cast(self.proc, ctypes.c_void_p))   # GWLP_WNDPROC

    def _fix(self, u, hwnd, edge, r):
        """Adjust the dragged window rect r so its client area (the picture) keeps self.ratio."""
        from ctypes import byref, wintypes
        win, client = wintypes.RECT(), wintypes.RECT()
        u.GetWindowRect(hwnd, byref(win))
        u.GetClientRect(hwnd, byref(client))
        fw = (win.right - win.left) - client.right               # frame (borders, title bar) around the picture
        fh = (win.bottom - win.top) - client.bottom
        cw, ch = max(1, r.right - r.left - fw), max(1, r.bottom - r.top - fh)
        if edge in (self.TOP, self.BOTTOM):                      # height dragged: width follows
            cw = round(ch * self.ratio)
        cw = max(self.min_w, cw)
        ch = round(cw / self.ratio)                              # width or a corner dragged: height follows
        if edge in (self.LEFT, self.TOPLEFT, self.BOTTOMLEFT):
            r.left = r.right - fw - cw
        else:
            r.right = r.left + fw + cw
        if edge in (self.TOP, self.TOPLEFT, self.TOPRIGHT):
            r.top = r.bottom - fh - ch
        else:
            r.bottom = r.top + fh + ch


def client_size(win):
    """(width, height) of the window's inner area in px, or None while it is minimized or closed."""
    try:
        _, _, w, h = cv2.getWindowImageRect(win)
    except cv2.error:
        return None
    return (w, h) if w > 0 and h > 0 else None


FIRST_SCALE = 1.25        # a new window: 13 px text is at most this many times larger, also on a very large screen


def fit_window(win, w, h, scale=None):
    """Size the window for a w x h picture. scale None: as large as fits the screen above the taskbar (at most FIRST_SCALE),
    top left. A number: at that scale (less if the screen is too small), staying where it is but inside the screen;
    a maximized or minimized window is left alone (returns False)."""
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        r = wintypes.RECT()
        u.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0)       # SPI_GETWORKAREA
        border = u.GetSystemMetrics(32) + u.GetSystemMetrics(92)    # SM_CXFRAME + SM_CXPADDEDBORDER
        fw, fh = 2 * border, u.GetSystemMetrics(4) + 2 * border     # + SM_CYCAPTION
        s = min(scale or FIRST_SCALE, (r.right - r.left - fw) / w, (r.bottom - r.top - fh) / h)
        x, y = r.left, r.top
        if scale:
            hwnd, now = u.FindWindowW(None, win), wintypes.RECT()
            if u.IsZoomed(hwnd) or u.IsIconic(hwnd):
                return False
            u.GetWindowRect(hwnd, ctypes.byref(now))
            if u.MonitorFromWindow(hwnd, 2) != u.MonitorFromPoint(wintypes.POINT(0, 0), 1):
                x, y = now.left, now.top                            # on another screen: do not pull it back
            else:
                x = max(r.left, min(now.left, r.right - int(w * s) - fw))
                y = max(r.top, min(now.top, r.bottom - int(h * s) - fh))
        cv2.resizeWindow(win, int(w * s), int(h * s))
        cv2.moveWindow(win, x, y)
    except Exception:
        cv2.resizeWindow(win, w, h)
    return True


def no_ime(win):
    """Keys typed in this window always arrive as English letters, also while the keyboard is set to 한글 (which stays
    set after a Korean name was typed in ask_text). Windows only."""
    try:
        import ctypes
        u, imm = ctypes.windll.user32, ctypes.windll.imm32
        hwnd = ctypes.c_void_p(u.FindWindowW(None, win))
        if hwnd:
            imm.ImmAssociateContext(hwnd, None)
            imm.ImmAssociateContextEx(hwnd, None, 1)            # 1 = IACE_CHILDREN: the picture inside the frame
    except (ImportError, AttributeError, OSError):
        pass


_tk = None


def _dialogs():
    """The hidden tkinter root of the questions below. Kept for good: tkinter must not be freed by another thread."""
    global _tk
    if _tk is None:
        import tkinter
        _tk = tkinter.Tk()
        _tk.withdraw()
        _tk.attributes("-topmost", True)                        # the questions open above the OpenCV window
    return _tk


def ask_text(title, prompt, value=""):
    """Small window with a text field (한글 can be typed). Returns the text, or None if cancelled."""
    from tkinter import simpledialog
    return simpledialog.askstring(title, prompt, initialvalue=value, parent=_dialogs())


def ask_yes(title, question):
    from tkinter import messagebox
    return messagebox.askyesno(title, question, default="no", parent=_dialogs())


def ask_form(title, intro, checks, fields):
    """Window with check boxes and text fields. checks: [(label, on, can be changed)]; fields: [(label, value)].
    Returns ([on, ...], [text, ...]), or None if cancelled. Enter = 확인, Esc = 취소."""
    import tkinter as tk
    root = _dialogs()
    top = tk.Toplevel(root)
    top.title(title)
    top.attributes("-topmost", True)
    top.resizable(False, False)
    result = []
    tk.Label(top, text=intro, justify="left", wraplength=440).pack(anchor="w", padx=16, pady=(14, 8))
    states = [tk.BooleanVar(top, on) for _, on, _ in checks]
    for (label, _, enabled), state in zip(checks, states):
        tk.Checkbutton(top, text=label, variable=state, state="normal" if enabled else "disabled").pack(anchor="w", padx=16)
    entries = []
    for label, value in fields:
        tk.Label(top, text=label).pack(anchor="w", padx=16, pady=(10, 0))
        entry = tk.Entry(top, width=60)
        entry.insert(0, value)
        entry.pack(padx=16)
        entries.append(entry)

    def done(_=None):
        result.append(([s.get() for s in states], [e.get().strip() for e in entries]))
        top.destroy()

    row = tk.Frame(top)
    row.pack(anchor="e", padx=16, pady=14)
    tk.Button(row, text="확인", width=10, command=done).pack(side="left", padx=(0, 8))
    tk.Button(row, text="취소", width=10, command=top.destroy).pack(side="left")
    top.bind("<Return>", done)
    top.bind("<Escape>", lambda _: top.destroy())
    if entries:
        entries[0].focus_force()
    top.grab_set()
    root.wait_window(top)
    return result[0] if result else None

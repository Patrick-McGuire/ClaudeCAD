"""pnr/toolbox/memguard.py - memory guard of the toolbox server (ideas100 I100).

- `private_mb()`: the process's committed private memory (MB; Windows GetProcessMemoryInfo, else /proc or resource).
- `hard_limit(mb)`: a Windows job object with a per-process committed-memory limit on this process (a backstop: an
  allocation over the limit fails with MemoryError instead of pushing the machine into swap).  Child processes
  (KiCad judge, flow stages) break away silently: they are not limited by it.
- `Watchdog`: a thread that polls the working set while a command runs; over the soft cap it raises KeyboardInterrupt
  in the main thread (`_thread.interrupt_main`), the command is aborted between two Python bytecodes and the server
  answers "ABORTED (memory cap)".  Commands only write the session's copper at their end, so an abort leaves it
  unchanged.
"""
import ctypes, os, sys, threading, time, _thread


def private_mb():
    if sys.platform == "win32":
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                        ("PrivateUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return c.PrivateUsage / 2 ** 20, c.WorkingSetSize / 2 ** 20, c.PeakWorkingSetSize / 2 ** 20
        return 0.0, 0.0, 0.0
    try:
        with open("/proc/self/status") as f:
            d = dict(l.split(":", 1) for l in f if ":" in l)
        rss = float(d["VmRSS"].split()[0]) / 1024
        return rss, rss, float(d.get("VmHWM", "0 kB").split()[0]) / 1024
    except OSError:
        return 0.0, 0.0, 0.0


_JOB = None


def hard_limit(mb):
    """per-process committed-memory limit through a job object (Windows only; returns a short status line)."""
    global _JOB
    if sys.platform != "win32" or not mb:
        return "no hard limit"
    from ctypes import wintypes

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class IOC(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

    class EXT(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", IOC), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return "hard limit: CreateJobObject failed (%d)" % ctypes.get_last_error()
    e = EXT()
    e.Basic.LimitFlags = 0x100 | 0x1000          # PROCESS_MEMORY | SILENT_BREAKAWAY_OK (children not limited)
    e.ProcessMemoryLimit = int(mb * 2 ** 20)
    if not k32.SetInformationJobObject(job, 9, ctypes.byref(e), ctypes.sizeof(e)):
        return "hard limit: SetInformationJobObject failed (%d)" % ctypes.get_last_error()
    if not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
        return "hard limit: AssignProcessToJobObject failed (%d)" % ctypes.get_last_error()
    _JOB = job
    return "hard limit %d MB per process (job object)" % mb


class Watchdog:
    """soft cap: while armed, poll private memory every `dt` s; over `cap_mb` interrupt the main thread once."""

    def __init__(self, cap_mb, dt=0.2):
        self.cap = cap_mb
        self.dt = dt
        self.armed = False
        self.fired = False
        self.peak = 0.0
        self.cmd = None
        self.t0 = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def arm(self, cmd):
        self.fired = False
        self.peak = private_mb()[1]
        self.cmd = cmd
        self.t0 = time.time()
        self.armed = True

    def disarm(self):
        self.armed = False

    def _run(self):
        while True:
            time.sleep(self.dt)
            if not self.armed or self.fired or not self.cap:
                continue
            m = private_mb()[1]
            self.peak = max(self.peak, m)
            if m > self.cap:
                self.fired = True
                _thread.interrupt_main()

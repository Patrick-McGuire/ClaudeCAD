"""python -m pnr.toolbox <cmd> [args]       (from the repo root; run `serve` once in the background first)

  python -m pnr.toolbox serve [--port 6097] [--memcap MB] [--hardcap MB]   the server (holds the session)
  python -m pnr.toolbox help                     command list
  python -m pnr.toolbox <cmd> ... [--port p]     one action, compact text reply
  python -m pnr.toolbox quit                     stop the server

Server (I100): commands run one at a time on the main thread; a read-only command (log, snaps, jobs, mem, busy,
help, sessions) is answered at once by the listener thread, also while a long command runs.  Memory: every command
runs under a soft cap (--memcap, default 1200 MB working set; over it the command is aborted and the session's
copper is unchanged) and the process under a hard job-object cap on committed memory (--hardcap, default 2500 MB;
committed memory runs well above the working set: numpy zero arrays are committed, not touched).  `mem` prints the
memory now, the peak of the last command and the caps; `memcap MB` changes the soft cap.
"""
import os, queue, sys, threading, time

PORT = 6097
KEY = b"i097-toolbox"
READONLY = {"log", "snaps", "jobs", "mem", "busy", "help", "sessions"}


def serve(port, memcap, hardcap):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gc
    import session, memguard
    from multiprocessing.connection import Listener
    print(memguard.hard_limit(hardcap), flush=True)
    wd = memguard.Watchdog(memcap)
    q = queue.Queue()
    state = dict(cmd=None, t=0.0, last_peak=0.0, last_cmd=None)

    def readonly(a):
        if a[0] == "mem":
            pm, ws, pk = memguard.private_mb()
            return ("memory: private %.0f MB, working set %.0f MB (process peak %.0f) | soft cap %s MB, hard cap %s MB | "
                    "running: %s | last command %s peak %.0f MB" % (pm, ws, pk, wd.cap, hardcap, state["cmd"] or "-",
                                                                    state["last_cmd"], state["last_peak"]))
        if a[0] == "busy":
            return "busy: %s (%.0fs)" % (" ".join(state["cmd"])[:200], time.time() - state["t"]) if state["cmd"] else "idle"
        return session.handle(a, readonly=True)

    def listen():
        with Listener(("127.0.0.1", port), authkey=KEY) as L:
            print("toolbox server on", port, flush=True)
            while True:
                try:
                    c = L.accept()
                    a = c.recv()
                except (OSError, EOFError):
                    continue
                if a and a[0] in READONLY:
                    try:
                        c.send(readonly(a))
                    except Exception as e:      # noqa: BLE001 - never let the listener die
                        try:
                            c.send("ERROR %s" % e)
                        except OSError:
                            pass
                    c.close()
                    continue
                q.put((c, a))
                if a == ["quit"]:
                    return
    threading.Thread(target=listen, daemon=True).start()
    while True:
        c, a = q.get()
        with c:
            if a == ["quit"]:
                c.send("bye"); break
            if a == ["reload"]:            # pick up code changes, keep the session state
                import importlib
                old = session.S.__dict__
                session = importlib.reload(session)
                session.S.__dict__.update(old)
                c.send("reloaded"); continue
            if a and a[0] == "memcap":
                wd.cap = float(a[1]) if len(a) > 1 else wd.cap
                c.send("soft memory cap %s MB" % wd.cap); continue
            state.update(cmd=a, t=time.time())
            wd.arm(a)
            try:
                res = session.handle(a)
                wd.disarm()
            except (KeyboardInterrupt, MemoryError) as e:
                wd.disarm()
                gc.collect()
                res = "ABORTED (%s): %s; peak %.0f MB, cap %s MB; the session copper is unchanged" % (
                    "memory cap" if wd.fired or isinstance(e, MemoryError) else "interrupted", " ".join(a)[:120],
                    wd.peak, wd.cap)
                try:
                    session.S.log("%s ABORT | %s | %s" % (time.strftime("%H:%M:%S"), " ".join(a)[:300], res[:200]))
                except Exception:      # noqa: BLE001
                    pass
            state.update(cmd=None, last_cmd=" ".join(a)[:80], last_peak=wd.peak)
            gc.collect()
            try:
                c.send(res)
            except OSError:              # the client went away (timeout): the session state is kept
                pass


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        import subprocess
        sys.exit(subprocess.call([sys.executable, "-m", "pnr.toolbox"] + sys.argv[1:], env=dict(os.environ, PYTHONHASHSEED="0")))
    argv = sys.argv[1:]
    port = int(os.environ.get("PNR_TOOLBOX_PORT", PORT))

    def take(flag, default):
        nonlocal argv
        if flag in argv:
            k = argv.index(flag); v = argv[k + 1]; argv = argv[:k] + argv[k + 2:]
            return v
        return default
    port = int(take("--port", port))
    if argv and argv[0] == "serve":
        serve(port, float(take("--memcap", 1200)), float(take("--hardcap", 2500)))
        return
    if argv and argv[0] == "local":          # no server: one process per call (slow; tests)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import session
        print(session.handle(argv[1:]))
        return
    from multiprocessing.connection import Client
    with Client(("127.0.0.1", port), authkey=KEY) as c:
        c.send(argv)
        print(c.recv())


if __name__ == "__main__":
    main()

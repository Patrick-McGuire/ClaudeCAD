# ClaudeCAD

Lets Claude Code read and edit the KiCad 10 PCB editor that is open right now, through KiCad's IPC API.
Edits land in the open session as normal undo steps ("Claude: ..."); nothing here saves the board.

Requires: KiCad 10 with Preferences > Plugins > **Enable KiCad API** on (interpreter: KiCad 10's `pythonw.exe`).
Dependencies (kicad-python 0.9.2 and its wheels) are vendored in `vendor/`; rebuild with `pip install --target vendor -r requirements.txt` (and `kicad_plugin/requirements.txt` into `kicad_plugin/vendor`). Run everything with KiCad's Python:

```
set PY="C:\Program Files\KiCad\10.0\bin\python.exe"
%PY% kb.py status
```

## kb.py commands (mm / degrees, JSON out)

| Command | What it does |
|---|---|
| `status` | board name, counts, active layer |
| `sel` | the user's current selection |
| `fp REF` | footprint incl. every pad's net and position |
| `list [text]` | footprints, filtered by ref/value |
| `net NAME` / `nets` | items on a net / all nets |
| `move REF --dx --dy` / `--to x,y` / `--rot` / `--drot` [`--force` for locked] | move/rotate (1 undo step) |
| `flip REF` | other side |
| `track P1 P2 ... [--width --layer --net]` | track through points; a point is `REF.PAD` or `x,y` |
| `via x,y|REF.PAD [--dia --drill --net]` | via |
| `delete ID...` | delete items by id (ids come from the other commands) |
| `select REF|REF.PAD ...` / `clear` | show the user something |
| `refill` | refill all zones |
| `drc [--full] [--parity]` | DRC of the *live, unsaved* board (via `get_as_string` + `kicad-cli`) |
| `svg [--layers]` / `render [--side]` | vector export / 3D render of the live board |
| `shot` | screenshot of the PCB editor window |
| `action NAME` | run a KiCad tool action |
| `py CODE` | run a kipy snippet against the live board (`b`, `fps`, `commit()` ... pre-bound; MCP: `kicad_python`) |

Notes: KiCad answers "busy" while the user is mid-drag; commands retry for a few seconds. `move` refuses locked
footprints unless `--force`.

## mcp_server.py

Dependency-free stdio MCP server exposing the same commands as `kicad_*` tools (screenshot and render return images).
Register it for a Claude Code session with e.g.
`claude --mcp-config mcp.json` where mcp.json is
`{"mcpServers": {"kicad": {"command": "C:\\Program Files\\KiCad\\10.0\\bin\\python.exe", "args": ["<this folder>\\mcp_server.py"]}}}`.

## Self-update

KiCad loads the pane straight from `kicad_plugin/` here, through a 10-line loader at
`<Documents>\KiCad\10.0\scripting\plugins\kicad_claude\__init__.py` (KiCad's documents folder, which follows your
Windows Documents location). So editing the files in this
folder is the whole update:
- `kb.py` changes are live on the next tool call, because the MCP server reloads it every call.
- Anything else (pane UI, MCP tool list, `prompt.md`) takes effect on **Reload**, the pane button, or the `pane_reload`
  MCP tool. Reload re-imports `claude_dock.py`, rebuilds the pane and resumes the same chat with `--resume`. It then
  sends a "continue" message, so Claude can verify its own change.
- The old pane is hidden and destroyed 8 s later. Destroying it immediately crashed KiCad inside wx `_html2.pyd`.

## kicad_plugin/ (the pane's source; KiCad loads it from here)

pywinpty is vendored in `kicad_plugin/vendor`; the log is `kicad_plugin/claude_dock.log`.
A legacy (SWIG) action plugin that docks Claude Code at the right of the PCB editor (toolbar button "Claude";
`AUTOSTART` file = open on start):
- **Terminal**: xterm.js in WebView2 + a Windows pseudo-console running `claude` with `--settings` (selection hook),
  `--mcp-config` (this bridge + viewer, env KICAD_CLAUDE_VIEWER) and `--append-system-prompt-file` (prompt.md + the
  open board's path). Nothing persistent is changed in Claude Code's config.
- **New / Resume**: Resume lists every Claude Code chat under ~/.claude/projects (search box), resumes it in its own
  folder with the KiCad tools attached.
- **Viewer** above the terminal (splitter): Claude's `viewer_show` (path png/jpg/svg/pdf/html/md/txt, or inline
  html/markdown) queues JSON into `<board>/.claude_kicad/viewer/`; the pane shows it, with back/forward, Open
  (external app) and Hide.
- **Attach**: drag files into the terminal (copied to `.claude_kicad/drops/`, path pasted); Ctrl+V pastes text,
  file paths or a clipboard image; Selection / Screenshot buttons; the selection is also attached to every message by
  the hook. Ctrl+C copies selected terminal text (otherwise interrupts), right click copies/pastes, Ctrl +/- font.
SWIG plugins still work in KiCad 10 but are expected to be removed in KiCad 11; the bridge itself uses the IPC API.

## License

Copyright (C) 2026 Patrick McGuire. ClaudeCAD is free software under the GNU General Public License v3.0; see
[LICENSE](LICENSE). Bundled third-party files keep their own MIT licenses; see [THIRD_PARTY.md](THIRD_PARTY.md).

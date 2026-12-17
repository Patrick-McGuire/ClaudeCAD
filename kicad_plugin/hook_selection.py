"""UserPromptSubmit hook: print the live KiCad PCB selection so Claude Code adds it to the prompt context."""
import sys

path = sys.argv[1] if len(sys.argv) > 1 else ""
try:
    with open(path, encoding="utf8") as f:
        sel = f.read().strip()
except OSError:
    sel = ""
if sel:
    print("Current KiCad PCB editor selection (attached automatically):")
    print(sel)

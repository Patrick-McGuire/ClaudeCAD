"""pnr.toolbox - board-level routing toolbox for an operator (agent) (ideas100 I097).

One server process per session holds the board model, the true-rule judge Router and the current copper; the CLI
(`python -m pnr.toolbox <cmd> ...`) sends one command and prints a compact text reply.  See pnr/README.md for the
goals, the commands and which tool fits which defect.
"""

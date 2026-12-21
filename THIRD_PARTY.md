# Third-party code

These files are copied unchanged into `kicad_plugin/web/`. Each is under the MIT License, which is reproduced below.

| File | Project | Copyright |
|---|---|---|
| `xterm.js`, `xterm.css` | [xterm.js](https://github.com/xtermjs/xterm.js) | Copyright (c) 2017-2019, The xterm.js authors; Copyright (c) 2014-2016, SourceLair Private Company; Copyright (c) 2012-2013, Christopher Jeffrey |
| `addon-fit.js` | [xterm.js](https://github.com/xtermjs/xterm.js) (`@xterm/addon-fit`) | Copyright (c) 2019, The xterm.js authors |
| `marked.min.js` | [marked](https://github.com/markedjs/marked) | Copyright (c) 2018+, MarkedJS; Copyright (c) 2011-2018, Christopher Jeffrey |

The Python dependencies in `vendor/` and `kicad_plugin/vendor/` are not committed. `requirements.txt` lists them, and each one keeps its own license.

## Auto-router dependencies (not bundled)

The auto-router in `pnr/` runs in its own virtual environment. You install its dependencies from PyPI with
`pip install -r pnr/requirements.txt`; none of them is committed to this repository. All of them are under licenses
compatible with the GPL v3:

| Package | Used for | License |
|---|---|---|
| [NumPy](https://numpy.org) | arrays, rasters | BSD-3-Clause |
| [SciPy](https://scipy.org) | image ops, MILP (`scipy.optimize.milp`, which bundles HiGHS, MIT) | BSD-3-Clause |
| [Shapely](https://github.com/shapely/shapely) | exact geometry (wraps GEOS, LGPL-2.1) | BSD-3-Clause |
| [Numba](https://numba.pydata.org) | JIT-compiled search kernels (with llvmlite, BSD-2-Clause; LLVM, Apache-2.0 with LLVM exception) | BSD-2-Clause |
| [Matplotlib](https://matplotlib.org) | optional PNG renders | Matplotlib License (PSF-based, BSD-style) |

The engine also calls KiCad's own `kicad-cli` and its `pcbnew` Python module (GPL-3.0-or-later) as separate
programs. KiCad is not bundled.

## MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Formatting & Parsing Helpers
# ---------------------------------------------------------------------------

def fmt_real(val: float) -> str:
    """Format a real float cleanly without trailing zeros or -0."""
    if abs(val) < 1e-12:
        val = 0.0
    text = f"{val:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def fmt_val(val, is_complex: bool = False) -> str:
    """Format a real or complex scalar cleanly (using i for imaginary unit)."""
    if not is_complex:
        return fmt_real(float(np.real(val)))

    c = complex(val)
    re = 0.0 if abs(c.real) < 1e-12 else c.real
    im = 0.0 if abs(c.imag) < 1e-12 else c.imag

    if im == 0.0:
        return fmt_real(re)

    if re == 0.0:
        if abs(im - 1.0) < 1e-12:
            return "i"
        if abs(im + 1.0) < 1e-12:
            return "-i"
        return f"{fmt_real(im)}i"

    sign = " + " if im > 0 else " - "
    mag = abs(im)
    im_str = "i" if abs(mag - 1.0) < 1e-12 else f"{fmt_real(mag)}i"
    return f"{fmt_real(re)}{sign}{im_str}"


def wrap_compound(text: str) -> str:
    """Wrap expressions with internal + or - in parentheses for clear formulas."""
    if " + " in text or " - " in text:
        return f"({text})"
    return text


def serialize_matrix(mat: np.ndarray, is_complex: bool = False) -> list[list[str]]:
    return [[fmt_val(val, is_complex) for val in row] for row in mat]


def parse_entry(val, is_complex: bool):
    """Parse a JSON cell value into a float or complex number."""
    if not is_complex:
        if isinstance(val, dict):
            return float(val["re"])
        return float(val)

    if isinstance(val, dict):
        return complex(float(val.get("re", 0.0)), float(val.get("im", 0.0)))
    if isinstance(val, (int, float)):
        return complex(float(val), 0.0)
    if isinstance(val, str):
        cleaned = val.replace(" ", "").replace("i", "j").replace("I", "j").replace("J", "j")
        return complex(cleaned)
    raise ValueError("Unsupported matrix entry type.")


# ---------------------------------------------------------------------------
# In-Place Cholesky Algorithm (A = R^T R for Real, A = R^* R for Complex)
# ---------------------------------------------------------------------------

def cholesky_fact_steps(A, is_complex: bool = False, tol: float = 1e-12) -> dict:
    """
    Runs the in-place upper-triangular Cholesky algorithm while recording every
    intermediate state of R and reporting symmetry/Hermitian or PD failures.
    """
    dtype = np.complex128 if is_complex else np.float64
    A_orig = np.array(A, dtype=dtype, copy=True)
    R = np.array(A, dtype=dtype, copy=True)
    m, n = R.shape
    steps = []

    steps.append({
        "title": "Initial Matrix R = A",
        "description": "In-place workspace R initialized with the input matrix A.",
        "formula_html": "R<sub>initial</sub> = A",
        "matrix": serialize_matrix(R, is_complex),
        "highlights": [],
        "error_cells": [],
        "zeroed_cells": [],
        "status": "init",
    })

    # 1. Symmetry / Hermitian check (checks both diagonal reality and off-diagonal pairs)
    if (not np.array_equal(R, R.conj().T)) or (m != n):
        bad_i, bad_j = 0, 0
        found = False
        for r in range(m):
            for c in range(r, n):
                if R[r, c] != np.conj(R[c, r]):
                    bad_i, bad_j = r, c
                    found = True
                    break
            if found:
                break

        msg = "A is not symmetric - Not Hermitian"
        if bad_i == bad_j:
            val_str = fmt_val(R[bad_i, bad_i], is_complex)
            detail = (
                f"{msg}: diagonal entry R[{bad_i+1},{bad_i+1}] = {val_str} is not real. "
                "Hermitian matrices require strictly real diagonal entries."
            )
            formula_html = (
                f"R<sub>{bad_i+1},{bad_i+1}</sub> = {val_str} &ne; "
                f"{fmt_val(np.conj(R[bad_i, bad_i]), is_complex)} = "
                f"conj(R<sub>{bad_i+1},{bad_i+1}</sub>)"
            )
            err_cells = [[bad_i, bad_i]]
        else:
            v_ij = fmt_val(R[bad_i, bad_j], is_complex)
            v_ji = fmt_val(R[bad_j, bad_i], is_complex)
            conj_ji = fmt_val(np.conj(R[bad_j, bad_i]), is_complex)
            if is_complex:
                detail = (
                    f"{msg}: R[{bad_i+1},{bad_j+1}] = {v_ij} does not equal "
                    f"conj(R[{bad_j+1},{bad_i+1}]) = {conj_ji} "
                    f"(given R[{bad_j+1},{bad_i+1}] = {v_ji})."
                )
                formula_html = (
                    f"R<sub>{bad_i+1},{bad_j+1}</sub> = {v_ij} &ne; "
                    f"{conj_ji} = conj(R<sub>{bad_j+1},{bad_i+1}</sub>)"
                )
            else:
                detail = (
                    f"{msg}: R[{bad_i+1},{bad_j+1}] = {v_ij} "
                    f"does not equal R[{bad_j+1},{bad_i+1}] = {v_ji}."
                )
                formula_html = (
                    f"R<sub>{bad_i+1},{bad_j+1}</sub> = {v_ij} "
                    f"&ne; {v_ji} = R<sub>{bad_j+1},{bad_i+1}</sub>"
                )
            err_cells = [[bad_i, bad_j], [bad_j, bad_i]]

        steps.append({
            "title": "Hermitian Check Failed" if is_complex else "Symmetry Check Failed",
            "description": detail,
            "formula_html": formula_html,
            "matrix": serialize_matrix(R, is_complex),
            "highlights": [],
            "error_cells": err_cells,
            "zeroed_cells": [],
            "status": "error",
        })
        return {
            "success": False,
            "is_complex": is_complex,
            "error_summary": detail,
            "steps": steps,
            "result": serialize_matrix(R, is_complex),
            "reconstructed": None,
            "max_error": None,
        }

    # 2. Main in-place row-elimination and row-scaling loop
    for i in range(m):
        # Clean tiny floating-point imaginary noise on Hermitian diagonal pivot
        if is_complex and abs(R[i, i].imag) < tol:
            R[i, i] = complex(R[i, i].real, 0.0)

        for j in range(i + 1, m):
            # Guard against division by zero when pivot R[i, i] == 0
            if abs(R[i, i]) <= tol:
                msg = (
                    f"Error in factorization: A is not positive definite! "
                    f"(Zero pivot encountered at R[{i+1},{i+1}] = 0 before dividing "
                    f"R[{j+1},{i+1}] / R[{i+1},{i+1}].)"
                )
                steps.append({
                    "title": f"Step i = {i+1} — Error at Pivot R[{i+1},{i+1}]",
                    "description": msg,
                    "formula_html": (
                        f"R<sub>{i+1},{i+1}</sub> = 0 &rArr; "
                        f"x = R<sub>{j+1},{i+1}</sub> / R<sub>{i+1},{i+1}</sub> (division by zero)"
                    ),
                    "matrix": serialize_matrix(R, is_complex),
                    "highlights": [],
                    "error_cells": [[i, i]],
                    "zeroed_cells": [],
                    "status": "error",
                })
                return {
                    "success": False,
                    "is_complex": is_complex,
                    "error_summary": msg,
                    "steps": steps,
                    "result": serialize_matrix(R, is_complex),
                    "reconstructed": None,
                    "max_error": None,
                }

            old_ji = R[j, i]
            pivot_ii = R[i, i]
            x = old_ji / pivot_ii
            R[j] = R[j] - x * R[i]
            if abs(R[j, i]) < tol:
                R[j, i] = 0.0 + 0.0j if is_complex else 0.0

            x_str = fmt_val(x, is_complex)
            old_ji_str = wrap_compound(fmt_val(old_ji, is_complex))
            pivot_str = wrap_compound(fmt_val(pivot_ii, is_complex))

            updated_cells = [[j, col] for col in range(i + 1, n)]
            steps.append({
                "title": f"Step i = {i+1} — Eliminate Entry R[{j+1},{i+1}] Using Row {i+1}",
                "description": (
                    f"Compute multiplier x = R[{j+1},{i+1}] / R[{i+1},{i+1}] = {x_str}, "
                    f"then update Row {j+1} in-place: R[{j+1}] ← R[{j+1}] − x · R[{i+1}]."
                ),
                "formula_html": (
                    f"x = {old_ji_str} / {pivot_str} = {x_str}<br>"
                    f"Row<sub>{j+1}</sub> &larr; Row<sub>{j+1}</sub> &minus; "
                    f"({x_str}) &middot; Row<sub>{i+1}</sub>"
                ),
                "matrix": serialize_matrix(R, is_complex),
                "highlights": updated_cells,
                "error_cells": [],
                "zeroed_cells": [[j, i]],
                "status": "ok",
            })

        # Positive-definite pivot check (real part must be strictly positive)
        pivot_real = float(np.real(R[i, i]))
        if pivot_real <= tol:
            if pivot_real < -tol:
                reason = (
                    f"Error in factorization: A is not positive definite! "
                    f"Pivot R[{i+1},{i+1}] = {fmt_real(pivot_real)} < 0, "
                    f"so √R[{i+1},{i+1}] is not real."
                )
                formula_html = (
                    f"R<sub>{i+1},{i+1}</sub> = {fmt_real(pivot_real)} &lt; 0 "
                    f"&rArr; &radic;({fmt_real(pivot_real)}) &notin; &Ropf;"
                )
            else:
                reason = (
                    f"Error in factorization: A is not positive definite! "
                    f"Pivot R[{i+1},{i+1}] = 0 (matrix is singular, cannot divide Row {i+1} by √0)."
                )
                formula_html = (
                    f"R<sub>{i+1},{i+1}</sub> = 0 &le; 0 "
                    f"&rArr; Row<sub>{i+1}</sub> / &radic;0 (undefined)"
                )

            steps.append({
                "title": f"Step i = {i+1} — Error at Pivot R[{i+1},{i+1}]",
                "description": reason,
                "formula_html": formula_html,
                "matrix": serialize_matrix(R, is_complex),
                "highlights": [],
                "error_cells": [[i, i]],
                "zeroed_cells": [],
                "status": "error",
            })
            return {
                "success": False,
                "is_complex": is_complex,
                "error_summary": reason,
                "steps": steps,
                "result": serialize_matrix(R, is_complex),
                "reconstructed": None,
                "max_error": None,
            }

        # Normalize row i by sqrt(R[i, i])
        scale = pivot_real ** 0.5
        R[i] /= scale
        if is_complex and abs(R[i, i].imag) < tol:
            R[i, i] = complex(R[i, i].real, 0.0)

        scaled_cells = [[i, col] for col in range(i, n)]
        steps.append({
            "title": f"Step i = {i+1} — Scale Row {i+1} by √R[{i+1},{i+1}]",
            "description": (
                f"Pivot R[{i+1},{i+1}] = {fmt_real(pivot_real)} > 0. "
                f"Divide Row {i+1} in-place by √({fmt_real(pivot_real)}) = {fmt_real(scale)}."
            ),
            "formula_html": (
                f"Row<sub>{i+1}</sub> &larr; Row<sub>{i+1}</sub> / &radic;({fmt_real(pivot_real)}) "
                f"= Row<sub>{i+1}</sub> / {fmt_real(scale)}"
            ),
            "matrix": serialize_matrix(R, is_complex),
            "highlights": scaled_cells,
            "error_cells": [],
            "zeroed_cells": [],
            "status": "ok",
        })

    reconstructed = R.conj().T @ R if is_complex else R.T @ R
    max_err = float(np.max(np.abs(A_orig - reconstructed)))

    return {
        "success": True,
        "is_complex": is_complex,
        "error_summary": None,
        "steps": steps,
        "result": serialize_matrix(R, is_complex),
        "reconstructed": serialize_matrix(reconstructed, is_complex),
        "max_error": f"{max_err:.2e}",
    }


# ---------------------------------------------------------------------------
# Flask Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return HTML_PAGE


@app.route("/api/factorize", methods=["POST"])
def api_factorize():
    payload = request.get_json(silent=True) or {}
    raw_matrix = payload.get("matrix")
    mode = payload.get("mode", "real")
    is_complex = (mode == "complex")

    if not isinstance(raw_matrix, list) or len(raw_matrix) not in (2, 3):
        return jsonify({"error": "Matrix must be 2×2 or 3×3."}), 400

    n = len(raw_matrix)
    try:
        parsed_rows = []
        for row in raw_matrix:
            if not isinstance(row, list) or len(row) != n:
                return jsonify({"error": "Matrix must be square (2×2 or 3×3)."}), 400
            parsed_rows.append([parse_entry(val, is_complex) for val in row])
        dtype = np.complex128 if is_complex else np.float64
        mat = np.array(parsed_rows, dtype=dtype)
    except (TypeError, ValueError):
        msg = (
            "All entries must be valid complex numbers (e.g., 3, 1+2i, -i)."
            if is_complex
            else "All entries must be valid real numbers."
        )
        return jsonify({"error": msg}), 400

    if mat.shape != (n, n) or not np.all(np.isfinite(mat)):
        return jsonify({"error": "All matrix entries must be finite numbers."}), 400

    return jsonify(cholesky_fact_steps(mat, is_complex=is_complex))


# ---------------------------------------------------------------------------
# Embedded Frontend (HTML / CSS / JS)
# ---------------------------------------------------------------------------

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Cholesky Factorization Demo</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --blue: #2563eb;
      --blue-bg: #dbeafe;
      --red: #dc2626;
      --red-bg: #fee2e2;
      --green: #15803d;
      --green-bg: #dcfce7;
      --gray-bg: #f1f5f9;
      --gray-text: #64748b;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }

    .container {
      max-width: 1060px;
      margin: 0 auto;
      padding: 28px 20px 60px;
    }

    header {
      margin-bottom: 24px;
    }

    header h1 {
      margin: 0 0 6px;
      font-size: 1.75rem;
      letter-spacing: -0.02em;
    }

    header p {
      margin: 0;
      color: var(--muted);
    }

    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 20px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }

    .controls-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 14px;
      margin-bottom: 20px;
    }

    .seg-group {
      display: inline-flex;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }

    .seg-btn {
      border: none;
      background: #fff;
      padding: 8px 16px;
      font-size: 0.94rem;
      font-weight: 600;
      cursor: pointer;
      color: var(--muted);
    }

    .seg-btn.active {
      background: var(--blue);
      color: #fff;
    }

    .input-section {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 24px;
    }

    .matrix-brackets {
      display: inline-grid;
      gap: 10px;
      padding: 12px 16px;
      border-left: 3px solid var(--text);
      border-right: 3px solid var(--text);
      border-radius: 6px;
      position: relative;
      background: #fff;
    }

    .matrix-brackets::before,
    .matrix-brackets::after {
      content: "";
      position: absolute;
      left: -3px;
      right: -3px;
      height: 10px;
      border-left: 3px solid var(--text);
      border-right: 3px solid var(--text);
      pointer-events: none;
    }

    .matrix-brackets::before {
      top: 0;
      border-top: 3px solid var(--text);
      border-radius: 6px 6px 0 0;
    }

    .matrix-brackets::after {
      bottom: 0;
      border-bottom: 3px solid var(--text);
      border-radius: 0 0 6px 6px;
    }

    .cell-input-wrap {
      display: flex;
      flex-direction: column;
      gap: 3px;
    }

    .cell-input-wrap label {
      font-size: 0.72rem;
      color: var(--muted);
      font-weight: 600;
    }

    .cell-input-wrap input {
      width: 96px;
      padding: 8px 10px;
      font-size: 0.98rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      text-align: center;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      background: #fff;
    }

    .matrix-brackets.complex-mode .cell-input-wrap input {
      width: 120px;
    }

    .action-btns {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }

    .run-btn {
      background: var(--blue);
      color: #fff;
      border: none;
      border-radius: 8px;
      padding: 11px 22px;
      font-size: 0.98rem;
      font-weight: 600;
      cursor: pointer;
    }

    .run-btn:hover { background: #1d4ed8; }

    .example-btn {
      background: #eff6ff;
      color: var(--blue);
      border: 1px solid #93c5fd;
      border-radius: 8px;
      padding: 10px 16px;
      font-size: 0.94rem;
      font-weight: 600;
      cursor: pointer;
    }

    .example-btn:hover {
      background: var(--blue-bg);
    }

    .secondary-btn {
      background: #fff;
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 16px;
      font-size: 0.94rem;
      font-weight: 600;
      cursor: pointer;
    }

    .secondary-btn:hover {
      background: #f1f5f9;
      color: var(--text);
    }

    .banner {
      border-radius: 10px;
      padding: 14px 18px;
      margin-bottom: 18px;
      font-weight: 500;
    }

    .banner.success {
      background: var(--green-bg);
      color: var(--green);
      border: 1px solid #86efac;
    }

    .banner.error {
      background: var(--red-bg);
      color: var(--red);
      border: 1px solid #fca5a5;
    }

    .summary-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 20px;
      margin-top: 12px;
    }

    .summary-box {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      text-align: center;
      overflow-x: auto;
    }

    .summary-box h4 {
      margin: 0 0 12px;
      font-size: 0.95rem;
    }

    .steps-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 12px;
    }

    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 0.84rem;
      color: var(--muted);
      margin-bottom: 16px;
    }

    .legend-dot {
      display: inline-block;
      width: 11px;
      height: 11px;
      border-radius: 3px;
      margin-right: 5px;
      vertical-align: middle;
    }

    .stepper-controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      margin-bottom: 14px;
    }

    .step-nav-btn {
      border: 1px solid var(--border);
      background: #fff;
      padding: 6px 14px;
      border-radius: 6px;
      font-weight: 600;
      cursor: pointer;
    }

    .step-nav-btn:hover:not(:disabled) {
      background: #f1f5f9;
    }

    .step-nav-btn:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }

    .jump-err-btn {
      border: 1px solid #fca5a5;
      background: #fff5f5;
      color: var(--red);
      padding: 6px 14px;
      border-radius: 6px;
      font-weight: 600;
      cursor: pointer;
    }

    .jump-err-btn:hover {
      background: var(--red-bg);
    }

    .step-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px 20px;
      margin-bottom: 14px;
    }

    .step-card.error-card {
      border: 2px solid var(--red);
      background: #fff5f5;
    }

    .step-title {
      margin: 0 0 6px;
      font-size: 1.05rem;
    }

    .step-card.error-card .step-title {
      color: var(--red);
    }

    .step-desc {
      margin: 0 0 14px;
      color: var(--muted);
      font-size: 0.94rem;
    }

    .step-body {
      display: grid;
      grid-template-columns: 1.15fr 1fr;
      gap: 18px;
      align-items: center;
    }

    @media (max-width: 760px) {
      .step-body { grid-template-columns: 1fr; }
    }

    .formula-box {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 1rem;
      overflow-x: auto;
      line-height: 1.7;
    }

    .error-card .formula-box {
      background: #fee2e2;
      border-color: #fca5a5;
      color: var(--red);
      font-weight: 600;
    }

    .matrix-display-wrap {
      display: flex;
      justify-content: center;
      overflow-x: auto;
    }

    .disp-matrix {
      display: inline-grid;
      gap: 6px;
      padding: 10px 14px;
      border-left: 2.5px solid var(--text);
      border-right: 2.5px solid var(--text);
      border-radius: 5px;
      background: #fff;
    }

    .disp-cell {
      min-width: 66px;
      padding: 6px 10px;
      text-align: center;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.93rem;
      border-radius: 5px;
      white-space: nowrap;
    }

    .cell-updated {
      background: var(--blue-bg);
      color: var(--blue);
      font-weight: 700;
      outline: 1.5px solid #93c5fd;
    }

    .cell-zeroed {
      background: var(--gray-bg);
      color: var(--gray-text);
    }

    .cell-error {
      background: var(--red-bg);
      color: var(--red);
      font-weight: 700;
      outline: 2px solid var(--red);
    }

    .caption {
      font-size: 0.82rem;
      color: var(--muted);
      margin-top: 8px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Upper-Triangular Cholesky Factorization Demo</h1>
      <p id="header-subtitle"></p>
    </header>

    <section class="panel">
      <div class="controls-row">
        <div class="seg-group" role="group" aria-label="Matrix Size">
          <button type="button" class="seg-btn" id="btn-2x2" onclick="setSize(2)">2 &times; 2</button>
          <button type="button" class="seg-btn active" id="btn-3x3" onclick="setSize(3)">3 &times; 3</button>
        </div>

        <div class="seg-group" role="group" aria-label="Number Field">
          <button type="button" class="seg-btn active" id="btn-real" onclick="setMode('real')">Real (&Ropf;)</button>
          <button type="button" class="seg-btn" id="btn-complex" onclick="setMode('complex')">Complex (&Copf;)</button>
        </div>

        <span class="caption" style="margin: 0;" id="mode-hint"></span>
      </div>

      <div class="input-section">
        <div id="matrix-input-grid" class="matrix-brackets"></div>
        <div>
          <div class="action-btns">
            <button type="button" class="run-btn" onclick="runFactorization()">Factorize Matrix</button>
            <button type="button" class="example-btn" id="btn-random" onclick="fillRandomPD()">Random PD Example</button>
            <button type="button" class="secondary-btn" onclick="clearInputs()">Clear</button>
          </div>
          <div class="caption" id="autofill-caption"></div>
        </div>
      </div>
    </section>

    <section id="result-area"></section>
  </div>

  <script>
    let currentSize = 3;
    let currentMode = "real"; // "real" or "complex"
    let lastResponse = null;
    let viewMode = "step"; // Default: "step" (Each Step), alternative: "all" (All Steps)
    let currentStepIdx = 0;

    function updateModeLabels() {
      const isComplex = currentMode === "complex";
      document.getElementById("btn-real").classList.toggle("active", !isComplex);
      document.getElementById("btn-complex").classList.toggle("active", isComplex);
      document.getElementById("btn-random").textContent = isComplex
        ? "Random HPD Example"
        : "Random PD Example";

      document.getElementById("header-subtitle").innerHTML = isComplex
        ? `Enter any 2&times;2 or 3&times;3 complex matrix <strong>A</strong> to factor it in-place into an upper triangular matrix <strong>R</strong> such that <strong>A = R<sup>*</sup>R</strong>.`
        : `Enter any 2&times;2 or 3&times;3 matrix <strong>A</strong> to factor it in-place into an upper triangular matrix <strong>R</strong> such that <strong>A = R<sup>T</sup>R</strong>.`;

      document.getElementById("mode-hint").textContent = isComplex
        ? "Accepts formats like 3, 1+2i, -i, or 2-3j. All entries are freely editable."
        : "All entries are freely editable.";

      document.getElementById("autofill-caption").textContent = isComplex
        ? "Blank cells default to 0. A blank off-diagonal entry mirrors the complex conjugate of its counterpart on factorize."
        : "Blank cells default to 0. A blank off-diagonal entry mirrors its symmetric counterpart on factorize.";
    }

    function setSize(n) {
      currentSize = n;
      document.getElementById("btn-2x2").classList.toggle("active", n === 2);
      document.getElementById("btn-3x3").classList.toggle("active", n === 3);
      lastResponse = null;
      currentStepIdx = 0;
      document.getElementById("result-area").innerHTML = "";
      buildInputGrid();
    }

    function setMode(mode) {
      if (mode === currentMode) return;
      currentMode = mode;
      lastResponse = null;
      currentStepIdx = 0;
      document.getElementById("result-area").innerHTML = "";
      updateModeLabels();
      buildInputGrid();
    }

    function buildInputGrid() {
      const grid = document.getElementById("matrix-input-grid");
      const isComplex = currentMode === "complex";
      grid.classList.toggle("complex-mode", isComplex);
      grid.style.gridTemplateColumns = `repeat(${currentSize}, auto)`;
      grid.innerHTML = "";

      for (let i = 0; i < currentSize; i++) {
        for (let j = 0; j < currentSize; j++) {
          const wrap = document.createElement("div");
          wrap.className = "cell-input-wrap";

          const label = document.createElement("label");
          label.setAttribute("for", `cell_${i}_${j}`);
          label.textContent = `A[${i+1},${j+1}]`;

          const input = document.createElement("input");
          input.type = isComplex ? "text" : "number";
          if (!isComplex) input.step = "any";
          input.id = `cell_${i}_${j}`;
          input.placeholder = isComplex ? (i === j ? "0" : "a+bi") : "0";
          input.autocomplete = "off";

          input.addEventListener("keydown", (e) => {
            if (e.key === "Enter") runFactorization();
          });

          wrap.appendChild(label);
          wrap.appendChild(input);
          grid.appendChild(wrap);
        }
      }
    }

    // -----------------------------------------------------------------------
    // Complex Parsing & Formatting Helpers (Frontend)
    // -----------------------------------------------------------------------

    function parseComplex(raw) {
      const s = raw.replace(/\s+/g, "").replace(/[jJI]/g, "i");
      if (!s) return null;

      const fullRe = /^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?i?|i)(?:[+-](?:(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?i?|i))*$/i;
      if (!fullRe.test(s)) return null;

      const terms = s.match(/[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?i?|i)/gi);
      if (!terms || terms.length > 2) return null;

      let re = 0;
      let im = 0;
      let reCount = 0;
      let imCount = 0;

      for (const t of terms) {
        if (t.endsWith("i")) {
          imCount++;
          const coeff = t.slice(0, -1);
          if (coeff === "" || coeff === "+") im += 1;
          else if (coeff === "-") im -= 1;
          else im += parseFloat(coeff);
        } else {
          reCount++;
          re += parseFloat(t);
        }
      }

      if (reCount > 1 || imCount > 1) return null;
      if (!Number.isFinite(re) || !Number.isFinite(im)) return null;
      return { re, im };
    }

    function fmtNumInput(v) {
      if (Math.abs(v) < 1e-12) return "0";
      return String(Number(v.toFixed(6)));
    }

    function formatComplexForInput(c) {
      const re = Math.abs(c.re) < 1e-12 ? 0 : c.re;
      const im = Math.abs(c.im) < 1e-12 ? 0 : c.im;
      if (im === 0) return fmtNumInput(re);
      if (re === 0) {
        if (Math.abs(im - 1) < 1e-12) return "i";
        if (Math.abs(im + 1) < 1e-12) return "-i";
        return `${fmtNumInput(im)}i`;
      }
      const sign = im > 0 ? "+" : "-";
      const mag = Math.abs(im);
      const imStr = Math.abs(mag - 1) < 1e-12 ? "i" : `${fmtNumInput(mag)}i`;
      return `${fmtNumInput(re)}${sign}${imStr}`;
    }

    // -----------------------------------------------------------------------
    // Random PD / HPD Generator
    // -----------------------------------------------------------------------

    function randInt(min, max) {
      return Math.floor(Math.random() * (max - min + 1)) + min;
    }

    function fillRandomPD() {
      const n = currentSize;

      if (currentMode === "real") {
        const R = Array.from({ length: n }, () => Array(n).fill(0));
        let hasNonZeroOffDiag = false;

        for (let i = 0; i < n; i++) {
          R[i][i] = randInt(1, 4);
          for (let j = i + 1; j < n; j++) {
            R[i][j] = randInt(-3, 3);
            if (R[i][j] !== 0) hasNonZeroOffDiag = true;
          }
        }

        if (!hasNonZeroOffDiag) {
          const sign = Math.random() < 0.5 ? -1 : 1;
          R[0][n - 1] = sign * randInt(1, 3);
        }

        // A = R^T * R
        for (let i = 0; i < n; i++) {
          for (let j = 0; j < n; j++) {
            let sum = 0;
            for (let k = 0; k < n; k++) sum += R[k][i] * R[k][j];
            document.getElementById(`cell_${i}_${j}`).value = sum;
          }
        }
      } else {
        // Random upper-triangular complex integer R with positive real diagonal
        const R = Array.from({ length: n }, () =>
          Array.from({ length: n }, () => ({ re: 0, im: 0 }))
        );
        let hasImagOffDiag = false;

        for (let i = 0; i < n; i++) {
          R[i][i] = { re: randInt(1, 3), im: 0 };
          for (let j = i + 1; j < n; j++) {
            const re = randInt(-2, 2);
            const im = randInt(-2, 2);
            R[i][j] = { re, im };
            if (im !== 0) hasImagOffDiag = true;
          }
        }

        // Guarantee at least one complex off-diagonal entry
        if (!hasImagOffDiag) {
          const sign = Math.random() < 0.5 ? -1 : 1;
          R[0][n - 1].im = sign * randInt(1, 2);
        }

        // A = R^* * R: A[i,j] = sum_k conj(R[k,i]) * R[k,j]
        for (let i = 0; i < n; i++) {
          for (let j = 0; j < n; j++) {
            let reSum = 0;
            let imSum = 0;
            for (let k = 0; k < n; k++) {
              const a = R[k][i]; // take conjugate: (a.re - i a.im)
              const b = R[k][j];
              reSum += a.re * b.re + a.im * b.im;
              imSum += a.re * b.im - a.im * b.re;
            }
            document.getElementById(`cell_${i}_${j}`).value = formatComplexForInput({
              re: reSum,
              im: imSum,
            });
          }
        }
      }

      lastResponse = null;
      currentStepIdx = 0;
      document.getElementById("result-area").innerHTML = "";
    }

    function clearInputs() {
      for (let i = 0; i < currentSize; i++) {
        for (let j = 0; j < currentSize; j++) {
          const el = document.getElementById(`cell_${i}_${j}`);
          if (el) el.value = "";
        }
      }
      lastResponse = null;
      currentStepIdx = 0;
      document.getElementById("result-area").innerHTML = "";
    }

    function readMatrix() {
      const isComplex = currentMode === "complex";
      const rawVals = [];

      // 1. Read every cell as a parsed value or null (if left blank)
      for (let i = 0; i < currentSize; i++) {
        const row = [];
        for (let j = 0; j < currentSize; j++) {
          const el = document.getElementById(`cell_${i}_${j}`);
          if (!isComplex && el.validity && el.validity.badInput) return null;
          const raw = el.value.trim();

          if (raw === "") {
            row.push(null);
          } else if (isComplex) {
            const parsed = parseComplex(raw);
            if (!parsed) return null;
            row.push(parsed);
          } else {
            const val = parseFloat(raw);
            if (!Number.isFinite(val)) return null;
            row.push(val);
          }
        }
        rawVals.push(row);
      }

      // 2. Fill blank cells: mirror counterpart (conjugated if complex), else 0
      const mat = [];
      for (let i = 0; i < currentSize; i++) {
        const row = [];
        for (let j = 0; j < currentSize; j++) {
          let val = rawVals[i][j];
          if (val === null) {
            if (i !== j && rawVals[j][i] !== null) {
              val = isComplex
                ? { re: rawVals[j][i].re, im: -rawVals[j][i].im }
                : rawVals[j][i];
            } else {
              val = isComplex ? { re: 0, im: 0 } : 0;
            }
            document.getElementById(`cell_${i}_${j}`).value = isComplex
              ? formatComplexForInput(val)
              : val;
          }
          row.push(val);
        }
        mat.push(row);
      }
      return mat;
    }

    async function runFactorization() {
      const mat = readMatrix();
      const area = document.getElementById("result-area");

      if (!mat) {
        const hint = currentMode === "complex"
          ? "Please enter valid complex numbers (e.g., 4, 1+2i, -i, j) or leave cells blank to auto-fill."
          : "Please enter valid real numbers or leave cells blank to auto-fill.";
        area.innerHTML = `<div class="banner error">${hint}</div>`;
        return;
      }

      try {
        const resp = await fetch("/api/factorize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: currentMode, matrix: mat }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          area.innerHTML = `<div class="banner error">${data.error || "Invalid input."}</div>`;
          return;
        }
        lastResponse = data;
        currentStepIdx = 0;
        renderResults();
      } catch (err) {
        area.innerHTML = `<div class="banner error">Could not reach the Flask server: ${err.message}</div>`;
      }
    }

    function renderMatrixHtml(mat, highlights = [], errorCells = [], zeroedCells = []) {
      const n = mat.length;
      const hiSet = new Set(highlights.map(([r, c]) => `${r},${c}`));
      const errSet = new Set(errorCells.map(([r, c]) => `${r},${c}`));
      const zeroSet = new Set(zeroedCells.map(([r, c]) => `${r},${c}`));

      let cells = "";
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const key = `${i},${j}`;
          let cls = "disp-cell";
          if (errSet.has(key)) cls += " cell-error";
          else if (hiSet.has(key)) cls += " cell-updated";
          else if (zeroSet.has(key)) cls += " cell-zeroed";
          cells += `<div class="${cls}">${mat[i][j]}</div>`;
        }
      }
      return `<div class="disp-matrix" style="grid-template-columns: repeat(${n}, auto);">${cells}</div>`;
    }

    function renderStepCard(step, idx) {
      const isErr = step.status === "error";
      const prefix = isErr ? "&#10060; " : "";
      return `
        <div class="step-card ${isErr ? "error-card" : ""}">
          <h3 class="step-title">${prefix}${idx}. ${step.title}</h3>
          <p class="step-desc">${step.description}</p>
          <div class="step-body">
            <div>
              <div class="caption" style="margin: 0 0 6px;">Operation</div>
              <div class="formula-box">${step.formula_html}</div>
            </div>
            <div>
              <div class="caption" style="margin: 0 0 6px; text-align: center;">In-Place Matrix R</div>
              <div class="matrix-display-wrap">
                ${renderMatrixHtml(step.matrix, step.highlights, step.error_cells, step.zeroed_cells)}
              </div>
            </div>
          </div>
        </div>
      `;
    }

    function setViewMode(mode) {
      viewMode = mode;
      renderResults();
    }

    function moveStep(delta) {
      if (!lastResponse) return;
      const maxIdx = lastResponse.steps.length - 1;
      currentStepIdx = Math.max(0, Math.min(maxIdx, currentStepIdx + delta));
      renderResults();
    }

    function jumpToStep(idx) {
      if (!lastResponse) return;
      const maxIdx = lastResponse.steps.length - 1;
      currentStepIdx = Math.max(0, Math.min(maxIdx, idx));
      renderResults();
    }

    document.addEventListener("keydown", (e) => {
      if (!lastResponse || viewMode !== "step") return;
      if (document.activeElement && document.activeElement.tagName === "INPUT") return;
      if (e.key === "ArrowRight") moveStep(1);
      if (e.key === "ArrowLeft") moveStep(-1);
    });

    function renderResults() {
      if (!lastResponse) return;
      const area = document.getElementById("result-area");
      const data = lastResponse;
      const isComplex = Boolean(data.is_complex);

      let topHtml = "";
      if (data.success) {
        const pdLabel = isComplex ? "Hermitian positive definite" : "symmetric positive definite";
        const verifyLabel = isComplex ? "R<sup>*</sup>R = A" : "R<sup>T</sup>R = A";
        topHtml = `
          <div class="panel">
            <div class="banner success">Factorization succeeded: the matrix is ${pdLabel}.</div>
            <div class="summary-grid">
              <div class="summary-box">
                <h4>Upper Triangular Factor R (Final Matrix)</h4>
                ${renderMatrixHtml(data.result)}
              </div>
              <div class="summary-box">
                <h4>Verification (${verifyLabel})</h4>
                ${renderMatrixHtml(data.reconstructed)}
                <div class="caption">Max reconstruction error: ${data.max_error}</div>
              </div>
            </div>
          </div>
        `;
      } else {
        topHtml = `
          <div class="panel">
            <div class="banner error">${data.error_summary}</div>
            <p class="step-desc" style="margin: 0;">
              Step through the trace below to see each in-place update leading up to where the error occurred (highlighted in red).
            </p>
          </div>
        `;
      }

      const total = data.steps.length;
      const lastIdx = total - 1;
      let stepsHtml = "";

      if (viewMode === "step") {
        const jumpErrHtml = !data.success && currentStepIdx !== lastIdx
          ? `<button type="button" class="jump-err-btn" onclick="jumpToStep(${lastIdx})">Jump to Error (Step ${lastIdx})</button>`
          : "";

        stepsHtml = `
          <div class="stepper-controls">
            <button type="button" class="step-nav-btn" onclick="moveStep(-1)" ${currentStepIdx === 0 ? "disabled" : ""}>&larr; Previous</button>
            <span>Step <strong>${currentStepIdx}</strong> of <strong>${lastIdx}</strong></span>
            <button type="button" class="step-nav-btn" onclick="moveStep(1)" ${currentStepIdx === lastIdx ? "disabled" : ""}>Next &rarr;</button>
            ${jumpErrHtml}
          </div>
          ${renderStepCard(data.steps[currentStepIdx], currentStepIdx)}
        `;
      } else {
        stepsHtml = data.steps.map((s, idx) => renderStepCard(s, idx)).join("");
      }

      area.innerHTML = `
        ${topHtml}
        <div class="steps-header">
          <h2 style="margin: 0; font-size: 1.3rem;">Execution Steps</h2>
          <div class="seg-group">
            <button type="button" class="seg-btn ${viewMode === "step" ? "active" : ""}" onclick="setViewMode('step')">Each Step</button>
            <button type="button" class="seg-btn ${viewMode === "all" ? "active" : ""}" onclick="setViewMode('all')">All Steps</button>
          </div>
        </div>
        <div class="legend">
          <span><span class="legend-dot" style="background: #93c5fd;"></span>Updated in-place</span>
          <span><span class="legend-dot" style="background: #cbd5e1;"></span>Eliminated to zero</span>
          <span><span class="legend-dot" style="background: #fca5a5;"></span>Error location</span>
        </div>
        ${stepsHtml}
      `;
    }

    // Initialize empty 3×3 Real grid on load
    updateModeLabels();
    setSize(3);
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
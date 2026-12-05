"""Power-system model.

``PowerSystem`` loads a case from ``systems/*.json``, builds the bus
admittance matrix, performs Kron reduction to generator internal buses and
computes the pre-fault equilibrium.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# ─────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────

class PowerSystem:
    """
    Encapsulates all network / machine data for a power-system case
    and exposes convenience methods for the PINN data pipeline.

    Parameters
    ----------
    params_path : str | Path
        Path to a case JSON file under ``systems/`` (e.g.
        ``systems/case9_ieee.json``, ``systems/case14_ieee.json``,
        ``systems/case30_ieee.json``).
    """

    def __init__(self, params_path: str | Path) -> None:
        self.params_path = Path(params_path)
        self._raw: dict = self._load_json()
        self._parse()
        self._run_loadflow()
        self._build_Y_bus_ci()
        self._warned_kron_condition = False
        self._build_Y_red_prefault()
        self._compute_initial_conditions()

    # ─── JSON loading ────────────────────────────────────────

    def _load_json(self) -> dict:
        if not self.params_path.exists():
            raise FileNotFoundError(f"Parameter file not found: {self.params_path}")
        with open(self.params_path) as f:
            return json.load(f)

    # ─── Parse ───────────────────────────────────────────────

    def _parse(self) -> None:
        p = self._raw

        self.n_bus: int = p["system"]["buses"]
        self.gen_buses: list[int] = p["system"]["gen_buses_0indexed"]
        self.load_buses: list[int] = [
            i for i in range(self.n_bus) if i not in self.gen_buses
        ]
        self.n_gen: int = len(self.gen_buses)

        Y_real = np.array(p["network"]["Y_bus"]["real"])
        Y_imag = np.array(p["network"]["Y_bus"]["imag"])
        self.Y_bus: np.ndarray = Y_real + 1j * Y_imag

        self._validate_generator_params()
        self.H   = np.array([p["generators"][f"gen_{i+1}"]["H_sec"]       for i in range(self.n_gen)])
        self.D   = np.array([p["generators"][f"gen_{i+1}"]["D_pu"]        for i in range(self.n_gen)])
        self.Xdp = np.array([p["generators"][f"gen_{i+1}"]["Xd_prime_pu"] for i in range(self.n_gen)])

        self._bus_params = p["buses"]

        PL = np.array([p["buses"][f"bus_{i+1}"]["pl_pu"] for i in range(self.n_bus)])
        QL = np.array([p["buses"][f"bus_{i+1}"]["ql_pu"] for i in range(self.n_bus)])
        self.SL: np.ndarray = PL + 1j * QL

        self.wb: float = 2.0 * np.pi * 60.0

        self._parse_line_params()

    def _validate_generator_params(self) -> None:
        required = ("H_sec", "D_pu", "Xd_prime_pu")
        gens = self._raw.get("generators", {})
        for i in range(self.n_gen):
            name = f"gen_{i+1}"
            if name not in gens:
                raise KeyError(f"Missing generator parameter block: {name}")
            missing = [key for key in required if key not in gens[name]]
            if missing:
                raise KeyError(f"Missing {name} parameter(s): {missing}")
            if float(gens[name]["H_sec"]) <= 0.0:
                raise ValueError(f"{name}.H_sec must be positive")
            if float(gens[name]["Xd_prime_pu"]) <= 0.0:
                raise ValueError(f"{name}.Xd_prime_pu must be positive")

    def _parse_line_params(self) -> None:
        """
        Load transmission line parameters from the case JSON.
        Verifies each line's series admittance against Y_bus off-diagonals.
        """
        p = self._raw

        if "network" not in p or "lines" not in p["network"]:
            raise KeyError(
                "Case JSON must include network.lines, so line faults and "
                "clearing are defined from the case data rather than hidden "
                "defaults.  See systems/*.json for the expected schema."
            )

        self._branch_params = {}
        self._line_params = {}
        for entry in p["network"]["lines"]:
            key = tuple(sorted((entry["from_bus"], entry["to_bus"])))
            status = int(entry.get("status", 1))
            tap_raw = entry.get("tap", entry.get("ratio", 0.0))
            tap = 1.0 if float(tap_raw) == 0.0 else float(tap_raw)
            shift = float(entry.get("shift_deg", entry.get("shift", 0.0)))
            branch = {
                "r_pu": float(entry["r_pu"]),
                "x_pu": float(entry["x_pu"]),
                "b_pu": float(entry["b_pu"]),
                "tap": tap,
                "shift_deg": shift,
                "status": status,
            }
            self._branch_params[key] = branch
            # The current line-fault/removal model is a symmetric pi-line
            # model.  Transformer branches with tap/phase shift are retained
            # as branch metadata but excluded from the removable line set.
            if status == 1 and abs(tap - 1.0) < 1e-12 and abs(shift) < 1e-12:
                self._line_params[key] = (
                    branch["r_pu"], branch["x_pu"], branch["b_pu"]
                )
        source = "JSON"

        n_ok, n_bad = 0, 0
        for (i, j), (r, x, _b) in self._line_params.items():
            y_expected = -1.0 / complex(r, x)
            y_actual   = self.Y_bus[i, j]
            if abs(y_expected - y_actual) / max(abs(y_expected), 1e-12) > 1e-4:
                n_bad += 1
                print(f"  [WARN] Line {i}-{j}: Y_bus[{i},{j}] = {y_actual:.6f} "
                      f"but line params give {y_expected:.6f}")
            else:
                n_ok += 1

        if n_bad > 0:
            print(f"  [WARN] {n_bad}/{n_ok+n_bad} ordinary lines have Y_bus mismatch "
                  f"with {source}.  Check branch indexing/taps or call set_line_params().")
        if self._branch_params and len(self._line_params) < len(self._branch_params):
            n_skip = len(self._branch_params) - len(self._line_params)
            print(f"  [INFO] Excluding {n_skip} transformer/phase-shift branch(es) "
                  "from removable line-fault set.")

    def set_line_params(
        self,
        line_params: dict[Tuple[int, int], Tuple[float, float, float]],
    ) -> None:
        """
        Override transmission line parameters.

        Parameters
        ----------
        line_params : dict
            ``{(from_bus, to_bus): (r_pu, x_pu, b_pu), ...}``
        """
        self._line_params = {
            tuple(sorted(k)): v for k, v in line_params.items()
        }
        self._branch_params = {
            key: {
                "r_pu": val[0],
                "x_pu": val[1],
                "b_pu": val[2],
                "tap": 1.0,
                "shift_deg": 0.0,
                "status": 1,
            }
            for key, val in self._line_params.items()
        }
        print(f"[PowerSystem] Line params updated ({len(self._line_params)} lines).")

    # ─── Power flow ──────────────────────────────────────────

    def _run_loadflow(self, bus_params: Optional[dict] = None) -> None:
        p = bus_params if bus_params is not None else self._bus_params
        N = self.n_bus
        Y = self.Y_bus

        Vm   = np.array([p[f"bus_{i+1}"]["vm_pu"]   for i in range(N)])
        Va   = np.array([p[f"bus_{i+1}"]["va_rad"]  for i in range(N)])
        Psch = np.array([p[f"bus_{i+1}"]["pg_pu"]   for i in range(N)]) \
             - np.array([p[f"bus_{i+1}"]["pl_pu"]   for i in range(N)])
        Qsch = np.array([p[f"bus_{i+1}"]["qg_pu"]   for i in range(N)]) \
             - np.array([p[f"bus_{i+1}"]["ql_pu"]   for i in range(N)])
        bt   = np.array([p[f"bus_{i+1}"]["bus_type"] for i in range(N)])

        pq = [i for i in range(N) if bt[i] == 3]
        pv = [i for i in range(N) if bt[i] == 2]
        ns = pv + pq

        for _ in range(50):
            V  = Vm * np.exp(1j * Va)
            Sc = V * np.conj(Y @ V)
            dP = Psch[ns] - Sc.real[ns]
            dQ = Qsch[pq] - Sc.imag[pq]
            if np.max(np.abs(np.concatenate([dP, dQ]))) < 1e-9:
                break
            I   = Y @ V
            dVm = np.diag(V);  dI = np.diag(I);  dVn = np.diag(V / np.abs(V))
            dSth = 1j * dVm @ np.conj(dI - Y @ dVm)
            dSV  = dVm @ np.conj(Y @ dVn) + np.conj(dI) @ dVn
            J    = np.block([
                [dSth.real[np.ix_(ns, ns)], dSV.real[np.ix_(ns, pq)]],
                [dSth.imag[np.ix_(pq, ns)], dSV.imag[np.ix_(pq, pq)]]
            ])
            dx      = np.linalg.solve(J, np.concatenate([dP, dQ]))
            Va[ns] += dx[:len(ns)]
            Vm[pq] += dx[len(ns):]

        self.V_lf: np.ndarray = Vm * np.exp(1j * Va)
        S_lf                   = self.V_lf * np.conj(Y @ self.V_lf)
        self.Pg_lf: np.ndarray = S_lf[self.gen_buses].real
        self.Qg_lf: np.ndarray = S_lf[self.gen_buses].imag
        # Generator terminal output.  Power-flow bus injection is net
        # S_bus = S_gen - S_load; generator currents require S_gen.
        self.Sg_lf: np.ndarray = S_lf[self.gen_buses] + self.SL[self.gen_buses]
        self.Vt_lf: np.ndarray = self.V_lf[self.gen_buses]

    # ─── Constant-impedance load absorption ──────────────────

    def _build_Y_bus_ci(self) -> None:
        self.Y_bus_ci = self.Y_bus.copy()
        for k in range(self.n_bus):
            if abs(self.SL[k]) > 1e-10:
                self.Y_bus_ci[k, k] += (
                    np.conj(self.SL[k]) / abs(self.V_lf[k]) ** 2
                )

    # ─── Kron reduction ──────────────────────────────────────

    def build_Y_red(self, Y_base: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Kron-reduce *Y_base* to an (n_gen×n_gen) reduced admittance matrix.

        Parameters
        ----------
        Y_base : (n_bus, n_bus) complex array.  Defaults to ``self.Y_bus_ci``.
        """
        if Y_base is None:
            Y_base = self.Y_bus_ci

        n_b   = Y_base.shape[0]
        n_g   = self.n_gen
        Y_aug = np.zeros((n_b + n_g, n_b + n_g), dtype=complex)
        Y_aug[:n_b, :n_b] = Y_base.copy()

        for i, gb in enumerate(self.gen_buses):
            y_tr     = 1.0 / (1j * self.Xdp[i])
            int_node = n_b + i
            Y_aug[gb,       gb      ] += y_tr
            Y_aug[int_node, int_node] += y_tr
            Y_aug[gb,       int_node] -= y_tr
            Y_aug[int_node, gb      ] -= y_tr

        Y11 = Y_aug[:n_b, :n_b]
        Y12 = Y_aug[:n_b, n_b:]
        Y21 = Y_aug[n_b:, :n_b]
        Y22 = Y_aug[n_b:, n_b:]
        cond_y11 = np.linalg.cond(Y11)
        if cond_y11 > 1e12 and not self._warned_kron_condition:
            print(f"WARNING: Kron reduction Y11 condition number is high: {cond_y11:.3e}")
            self._warned_kron_condition = True
        return Y22 - Y21 @ np.linalg.solve(Y11, Y12)

    def _build_Y_red_prefault(self) -> None:
        self.Y_red_prefault: np.ndarray = self.build_Y_red()

    # ─── Single line removal ─────────────────────────────────

    def build_Y_bus_line_removed(
        self,
        from_bus: int,
        to_bus: int,
        include_loads: bool = True,
    ) -> np.ndarray:
        """
        Return a copy of the admittance matrix with line (from_bus, to_bus) removed.

        Uses the π-model:
          - series admittance  y_s = 1 / (r + jx)
          - shunt admittance   jb/2  at each end

        Parameters
        ----------
        from_bus, to_bus : int
            0-indexed global bus numbers.
        include_loads : bool
            If True (default), start from ``Y_bus_ci`` (loads absorbed).
            If False, start from ``Y_bus`` (raw).

        Returns
        -------
        Y_post : ndarray (n_bus, n_bus), complex
        """
        key = tuple(sorted((from_bus, to_bus)))
        if key not in self._line_params:
            raise ValueError(
                f"No line parameters for ({from_bus}, {to_bus}).  "
                f"Available: {sorted(self._line_params.keys())}"
            )
        r, x, b = self._line_params[key]
        y_series = 1.0 / complex(r, x)
        y_shunt  = 1j * b / 2.0

        Y_base = self.Y_bus_ci if include_loads else self.Y_bus
        Y_post = Y_base.copy()

        Y_post[from_bus, to_bus]   += y_series
        Y_post[to_bus,   from_bus] += y_series
        Y_post[from_bus, from_bus] -= (y_series + y_shunt)
        Y_post[to_bus,   to_bus]   -= (y_series + y_shunt)

        return Y_post

    # ─── Multiple line removal ────────────────────────────────

    def build_Y_bus_lines_removed(
        self,
        lines: List[Tuple[int, int]],
        include_loads: bool = True,
    ) -> np.ndarray:
        """
        Return a copy of the admittance matrix with all lines in *lines* removed.

        Applies the π-model correction for each line sequentially.
        Suitable for "trip_fault_bus_lines" clearing where the protection
        system opens every feeder connected to the faulted bus.

        Parameters
        ----------
        lines : list of (from_bus, to_bus) tuples, 0-indexed
            Lines to remove.  Duplicates are silently skipped.
        include_loads : bool
            Passed to each individual line-removal step.

        Returns
        -------
        Y_post : ndarray (n_bus, n_bus), complex

        Raises
        ------
        ValueError
            If any line is not found in ``self._line_params``.
        """
        if not lines:
            Y_base = self.Y_bus_ci if include_loads else self.Y_bus
            return Y_base.copy()

        # Deduplicate while preserving order
        seen: set = set()
        unique_lines: list[Tuple[int, int]] = []
        for ln in lines:
            key = tuple(sorted(ln))
            if key not in seen:
                seen.add(key)
                unique_lines.append(ln)

        # Start from the appropriate base matrix
        Y_base = self.Y_bus_ci if include_loads else self.Y_bus
        Y_post = Y_base.copy()

        for from_bus, to_bus in unique_lines:
            key = tuple(sorted((from_bus, to_bus)))
            if key not in self._line_params:
                raise ValueError(
                    f"No line parameters for ({from_bus}, {to_bus}).  "
                    f"Available: {sorted(self._line_params.keys())}"
                )
            r, x, b = self._line_params[key]
            y_series = 1.0 / complex(r, x)
            y_shunt  = 1j * b / 2.0

            Y_post[from_bus, to_bus]   += y_series
            Y_post[to_bus,   from_bus] += y_series
            Y_post[from_bus, from_bus] -= (y_series + y_shunt)
            Y_post[to_bus,   to_bus]   -= (y_series + y_shunt)

        return Y_post

    # ─── Line fault injection (NEW) ──────────────────────────

    def build_Y_bus_line_fault(
        self,
        line_key: Tuple[int, int],
        alpha: float,
        lambda_pos: float = 0.5,
        include_loads: bool = True,
    ) -> np.ndarray:
        """
        Return the (n_bus × n_bus) admittance matrix for a shunt fault
        injected at a fractional position along a transmission line.

        Mathematical formulation
        ------------------------
        Given the original π-model for line (i, j):
          - series admittance:  y_s = 1 / (r + j·x)
          - total shunt:        b   (susceptance in pu)
          - half shunt at each end: j·b/2

        A fault at fractional position λ ∈ (0, 1) from bus i splits the
        line into two sub-segments and introduces a virtual fault node f:

          Segment A  (i → f, fraction λ):
            y_A        = y_s / λ          (series admittance, scaled by length)
            j·b·λ/2    at bus i  (shunt, scaled by segment fraction)
            j·b·λ/2    at node f (shunt, scaled by segment fraction)

          Segment B  (f → j, fraction 1−λ):
            y_B        = y_s / (1−λ)
            j·b·(1−λ)/2  at node f
            j·b·(1−λ)/2  at bus j

        At node f, add the fault shunt admittance:
            y_fault = alpha · y_s
        where alpha ∈ [0, 1]:
            alpha = 0  → no fault (transparent)
            alpha = 1  → bolted 3-phase fault referenced to line series admittance
        For intermediate alpha, the fault is a shunt to ground whose severity
        scales with the line's own admittance magnitude, keeping alpha dimensionless.

        NOTE on bolted fault convention:
        A true bolted fault corresponds to a shunt admittance → ∞.  Using
        alpha · y_s as the shunt is a finite-severity approximation that is
        both physically meaningful and numerically stable.  For studies requiring
        the strict bolted limit, use alpha >> 1 (e.g. alpha = 1e3).

        Kron elimination of node f:
        The (n_bus+1) × (n_bus+1) augmented matrix is partitioned as:
            [Y11  Y12]   Y11: n_bus × n_bus  (original buses)
            [Y21  Y22]   Y22: scalar         (fault node self-admittance)

        After Kron elimination:
            Y_reduced = Y11 − Y12 · (1 / Y22) · Y21

        This returns an (n_bus × n_bus) matrix in the same shape as Y_bus,
        with the virtual fault node algebraically eliminated.

        Parameters
        ----------
        line_key : tuple(int, int)
            (from_bus, to_bus), 0-indexed. Order does not matter; the key
            is normalised internally.
        alpha : float
            Fault severity in [0, ∞).
              0     → no fault
              1     → fault admittance equals line series admittance
              >1    → heavier fault (approaches bolted limit as alpha → ∞)
        lambda_pos : float, optional
            Fault position along the line measured from from_bus.
            0 < lambda_pos < 1.  Default: 0.5 (midpoint).
        include_loads : bool, optional
            If True (default), start from ``Y_bus_ci`` (loads pre-absorbed).
            If False, start from ``Y_bus`` (raw network only; for DAE path).

        Returns
        -------
        Y_faulted : ndarray (n_bus, n_bus), complex
            Admittance matrix with the line fault active.

        Raises
        ------
        ValueError
            If the line is not found in ``_line_params`` or if lambda_pos
            is outside (0, 1).

        Example
        -------
        >>> # Mid-point fault on line 4-6 (0-indexed: 3-5), severity 0.8
        >>> Y_f = sys.build_Y_bus_line_fault((3, 5), alpha=0.8, lambda_pos=0.5)
        >>> Y_red_fault = sys.build_Y_red(Y_f)
        """
        # ── Input validation ─────────────────────────────────
        key = tuple(sorted(line_key))
        if key not in self._line_params:
            raise ValueError(
                f"No line parameters for {line_key}.  "
                f"Available: {sorted(self._line_params.keys())}"
            )
        if not (0.0 < lambda_pos < 1.0):
            raise ValueError(
                f"lambda_pos must be in (0, 1), got {lambda_pos}."
            )

        from_bus, to_bus = key
        r, x, b = self._line_params[key]

        # ── Line admittances ─────────────────────────────────
        y_s = 1.0 / complex(r, x)           # total series admittance
        lam = lambda_pos
        mu  = 1.0 - lam

        y_A = y_s / lam                      # segment A series admittance (i → f)
        y_B = y_s / mu                       # segment B series admittance (f → j)

        y_fault = alpha * y_s                # fault shunt admittance at node f

        # ── Build augmented (n_bus+1) × (n_bus+1) matrix ────
        #
        # Formulation: split SERIES admittance only at virtual node f.
        # The original π shunt (jb/2) stays at bus i and bus j unchanged.
        # No shunt is placed at node f — only the fault shunt y_fault.
        #
        # This guarantees:  alpha=0  →  Kron elimination exactly recovers
        # the original Y_bus.
        # Proof: with y_fault=0, Y22 = y_A + y_B = y_s/(lam·mu),
        # Kron correction to (i,j) = y_A·y_B/Y22 = y_s  ✓ (restores removed series).
        #
        n    = self.n_bus
        f    = n                             # index of virtual fault node
        Y_base = self.Y_bus_ci if include_loads else self.Y_bus
        Y_aug = np.zeros((n + 1, n + 1), dtype=complex)
        Y_aug[:n, :n] = Y_base.copy()

        # Remove the original line's SERIES contribution only.
        # Terminal shunts (jb/2 at from_bus and to_bus) stay in the base matrix.
        Y_aug[from_bus, to_bus]   += y_s
        Y_aug[to_bus,   from_bus] += y_s
        Y_aug[from_bus, from_bus] -= y_s
        Y_aug[to_bus,   to_bus]   -= y_s

        # Add series sub-segment A  (from_bus → f), pure series, no shunt at f:
        Y_aug[from_bus, from_bus] += y_A
        Y_aug[f,        f       ] += y_A
        Y_aug[from_bus, f       ] -= y_A
        Y_aug[f,        from_bus] -= y_A

        # Add series sub-segment B  (f → to_bus), pure series, no shunt at f:
        Y_aug[f,      f     ] += y_B
        Y_aug[to_bus, to_bus] += y_B
        Y_aug[f,      to_bus] -= y_B
        Y_aug[to_bus, f     ] -= y_B

        # Add fault shunt at node f:
        Y_aug[f, f] += y_fault

        # ── Kron-eliminate node f ────────────────────────────
        # Y_faulted = Y11 − Y12 * (1/Y22_ff) * Y21
        Y11 = Y_aug[:n, :n]
        Y12 = Y_aug[:n, f:f+1]               # column vector  (n, 1)
        Y21 = Y_aug[f:f+1, :n]               # row vector     (1, n)
        Y22_ff = Y_aug[f, f]                  # scalar

        if abs(Y22_ff) < 1e-20:
            raise RuntimeError(
                "Fault node self-admittance is near zero; Kron elimination "
                "is ill-conditioned.  Check alpha and lambda_pos."
            )

        Y_faulted = Y11 - (Y12 / Y22_ff) @ Y21

        return Y_faulted

    # ─── Topology query helpers ───────────────────────────────

    def find_lines_at_bus(self, bus_idx: int) -> List[Tuple[int, int]]:
        """
        Return all ordinary transmission lines connected to *bus_idx*.

        Transformer branches with off-nominal tap/phase shift are retained in
        ``_branch_params`` but are absent from ``_line_params`` and therefore
        never returned by this helper.

        Parameters
        ----------
        bus_idx : int
            0-indexed global bus number.

        Returns
        -------
        list of (from_bus, to_bus) tuples (sorted, from_bus < to_bus)

        Example
        -------
        >>> sys.find_lines_at_bus(4)   # bus 5 in 1-indexed notation
        [(3, 4), (4, 6)]
        """
        return [
            (i, j)
            for (i, j) in sorted(self._line_params.keys())
            if i == bus_idx or j == bus_idx
        ]

    def get_removable_lines(self) -> List[Tuple[int, int]]:
        """Return ordinary pi-model lines eligible for line fault/removal."""
        return sorted(self._line_params.keys())

    # ─── Initial conditions ───────────────────────────────────

    def _compute_initial_conditions(self) -> None:
        Ig      = np.conj(self.Sg_lf) / np.conj(self.Vt_lf)
        E_prime = self.Vt_lf + 1j * self.Xdp * Ig

        self.E_mag:  np.ndarray = np.abs(E_prime)
        self.delta0: np.ndarray = np.angle(E_prime)
        self.omega0: np.ndarray = np.ones(self.n_gen)

        self.Pm0: np.ndarray = self.Sg_lf.real.copy()

    # ─── Electrical power helper ─────────────────────────────


    # ─── Faulted Y helpers ───────────────────────────────────

    def build_Y_bus_fault(self, fault_type: int, fault_loc: int, alpha: float) -> np.ndarray:
        """
        Return the n_bus×n_bus admittance matrix for the faulted network.

        Parameters
        ----------
        fault_type : 0 = none, 1 = gen-bus elec, 2 = load-bus elec,
                     3 = mechanical, 4 = line fault
        fault_loc  : index into gen_buses (type 1), load_buses (type 2),
                     or ``get_removable_lines()`` (type 4)
        alpha      : fault severity in [0, 1] for types 1/2;
                     fault severity in [0, ∞) for type 4.

        Notes for fault_type 4
        ----------------------
        ``fault_loc`` is treated as an integer index into the list returned by
        ``get_removable_lines()``.  The fault position defaults to the line
        midpoint (lambda_pos=0.5).  To control fault position, call
        ``build_Y_bus_line_fault`` directly.
        """
        Y = self.Y_bus_ci.copy()
        if fault_type == 1:
            fbus = self.gen_buses[fault_loc]
            Y[fbus, fbus] += alpha * self.Y_bus_ci[fbus, fbus]
        elif fault_type == 2:
            fbus = self.load_buses[fault_loc]
            Y[fbus, fbus] += alpha * self.Y_bus_ci[fbus, fbus]
        elif fault_type == 4:
            lines = self.get_removable_lines()
            if fault_loc >= len(lines):
                raise ValueError(
                    f"fault_loc={fault_loc} out of range for fault_type=4.  "
                    f"There are {len(lines)} removable lines (0-indexed)."
                )
            line_key = lines[fault_loc]
            # Returns Kron-eliminated n_bus × n_bus matrix directly
            Y = self.build_Y_bus_line_fault(line_key, alpha, lambda_pos=0.5,
                                            include_loads=True)
        # fault_type 0 and 3: Y_bus unchanged (Pm perturbation handled in datagen)
        return Y

    def get_fault_bus(self, fault_type: int, fault_loc: int) -> int:
        """
        Return the global 0-indexed bus number for a fault specification.

        Parameters
        ----------
        fault_type : 1 (gen-bus) or 2 (load-bus)
        fault_loc  : local index into gen_buses or load_buses

        Returns
        -------
        int  global bus number

        Raises
        ------
        ValueError  for fault_type not in {1, 2}
        """
        if fault_type == 1:
            return self.gen_buses[fault_loc]
        elif fault_type == 2:
            return self.load_buses[fault_loc]
        else:
            raise ValueError(f"get_fault_bus: fault_type must be 1 or 2, got {fault_type}")

    # ─── Operating-point override ────────────────────────────


    # ─── pinn_params factory ─────────────────────────────────

    def get_pinn_params(
        self,
        fault_type: int,
        fault_loc:  int = 0,
    ) -> dict:
        """
        Return the ``pinn_params`` dict expected by ``ESPINN``.

        New fields in this version
        --------------------------
        ``t_clear_sweep_mode`` : bool
            Set to True by DataGenerator.save() when t_clear is a sweep dimension.
        ``x_train_cols`` : list[str]
            Column names for X_train.
        ``fault_bus_global`` : int
            Global 0-indexed bus number of the faulted bus (types 1/2 only).
        ``line_fault_key`` : tuple | None
            For fault_type=4: the (from_bus, to_bus) key of the faulted line.
        """
        if fault_type == 1:
            fbus     = self.gen_buses[fault_loc]
            Y_fb_ref = complex(self.Y_bus_ci[fbus, fbus])
        elif fault_type == 2:
            fbus     = self.load_buses[fault_loc]
            Y_fb_ref = complex(self.Y_bus_ci[fbus, fbus])
        elif fault_type == 4:
            lines    = self.get_removable_lines()
            fbus     = 0          # no single bus; use 0 as placeholder
            Y_fb_ref = 0.0
        else:
            fbus     = 0
            Y_fb_ref = 0.0

        line_fault_key = None
        if fault_type == 4:
            lines = self.get_removable_lines()
            if fault_loc < len(lines):
                line_fault_key = lines[fault_loc]

        return {
            # timing placeholders — overwritten by FaultConfig at data-gen time
            "t_fault"       : 0.2,
            "t_clear"       : 1.2,
            # fault identity
            "fault_type"    : fault_type,
            "fault_loc"     : fault_loc,
            "fault_bus_global": fbus,
            "Y_fb_ref"      : Y_fb_ref,
            # generator physics
            "H"             : self.H,
            "D"             : self.D,
            "wb"            : self.wb,
            "V"             : self.E_mag,
            "Xdp"           : self.Xdp,
            # network
            "Ymag"          : np.abs(self.Y_red_prefault),
            "Yphi"          : np.angle(self.Y_red_prefault),
            "Y_bus"         : self.Y_bus_ci,
            "gen_buses"     : self.gen_buses,
            "load_buses"    : self.load_buses,
            # fault-type-3 specific
            "mech_fault_gen": 0,
            "mech_fault_scale": 1.0,
            "Pm0"           : self.Pm0,
            # fault-type-4 specific (NEW)
            "line_fault_key": line_fault_key,
            "line_fault_lambda": 0.5,         # default midpoint
            # alpha range (overwritten by DataGenerator.generate())
            "a_low"         : 0.0,
            "a_high"        : 1.0,
            "n_alphas"      : 101,
            # t_clear sweep — overwritten by DataGenerator.save()
            "t_clear_sweep_mode": False,
            "x_train_cols"  : ["t", "alpha"],
            # line data
            "removable_lines": self.get_removable_lines(),
            "line_params": dict(self._line_params),
            "branch_params": dict(self._branch_params),
        }

    # ─── Pretty-print ────────────────────────────────────────

    def summary(self) -> None:
        system_name = self._raw.get("system", {}).get("name", "Power system")
        print("=" * 55)
        print(f"  {system_name}  ({self.n_bus} buses, {self.n_gen} generators)")
        print("=" * 55)
        print(f"  gen_buses  : {self.gen_buses}")
        print(f"  load_buses : {self.load_buses}")
        print(f"  delta0     : {np.round(self.delta0, 6)}")
        print(f"  E_mag      : {np.round(self.E_mag,  6)}")
        print(f"  Pm0        : {np.round(self.Pm0,    6)}")
        print(f"  removable lines : {self.get_removable_lines()}")
        if self._branch_params and len(self._branch_params) != len(self._line_params):
            print(f"  branch count    : {len(self._branch_params)} total, "
                  f"{len(self._line_params)} ordinary removable")
        print("=" * 55)
        # Print connectivity for each load bus
        print("  Bus connectivity (transmission lines only):")
        for bus in self.load_buses:
            lines = self.find_lines_at_bus(bus)
            print(f"    bus {bus:2d} → {lines}")
        print("=" * 55)
        # Print line fault index map (NEW)
        print("  Line fault index map (fault_type=4, fault_loc → line):")
        for idx, line in enumerate(self.get_removable_lines()):
            print(f"    fault_loc={idx} → line {line}")
        print("=" * 55)

"""Full-network differential-algebraic (DAE) reference solver.

Two-axis machine models with a trapezoidal integrator and algebraic network
equations, used as an independent reference for the reduced swing model.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod

import numpy as np
import torch
from torch.autograd.functional import jacobian


# ==============================================================
# System data loader
# ==============================================================

def get_system_data(params: dict) -> dict:
    N_bus      = params['system']['buses']
    gen_buses  = params['system']['gen_buses_0indexed']
    load_buses = [i for i in range(N_bus) if i not in gen_buses]

    Y_real = np.array(params['network']['Y_bus']['real'])
    Y_imag = np.array(params['network']['Y_bus']['imag'])
    Y_adm  = Y_real + 1j * Y_imag

    N   = len(gen_buses)
    _validate_generator_params(params, N)
    H   = np.array([params['generators'][f'gen_{i+1}']['H_sec']       for i in range(N)])
    D   = np.array([params['generators'][f'gen_{i+1}']['D_pu']        for i in range(N)])
    Xdp = np.array([params['generators'][f'gen_{i+1}']['Xd_prime_pu'] for i in range(N)])

    vm_ini = np.array([params['buses'][f'bus_{i+1}']['vm_pu']  for i in range(N_bus)])
    va_ini = np.array([params['buses'][f'bus_{i+1}']['va_rad'] for i in range(N_bus)])
    pg_ini = np.array([params['buses'][f'bus_{i+1}']['pg_pu']  for i in range(N_bus)])
    qg_ini = np.array([params['buses'][f'bus_{i+1}']['qg_pu']  for i in range(N_bus)])
    pl_ini = np.array([params['buses'][f'bus_{i+1}']['pl_pu']  for i in range(N_bus)])
    ql_ini = np.array([params['buses'][f'bus_{i+1}']['ql_pu']  for i in range(N_bus)])

    return {
        'N_bus': N_bus, 'N_gen': N,
        'gen_buses': gen_buses, 'load_buses': load_buses,
        'machine_buses': np.array(gen_buses),
        'frequency_hz': float(params.get('system', {}).get('frequency_hz', 60.0)),
        'Y_adm': Y_adm,
        'H': H, 'D': D, 'Xdp': Xdp,
        'vm_ini': vm_ini, 'va_ini': va_ini,
        'pg_ini': pg_ini, 'qg_ini': qg_ini,
        'pl_ini': pl_ini, 'ql_ini': ql_ini,
        'bus_params': params['buses'],
    }


# ==============================================================
# Machine parameters
# ==============================================================

def _validate_generator_params(params: dict, n_gen: int) -> None:
    required = ("H_sec", "D_pu", "Xd_prime_pu")
    gens = params.get("generators", {})
    for i in range(n_gen):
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


def get_machine_params(params: dict):
    """
    Extract H, D (damping), Xd', Rs from the JSON params dict.

    Returns
    -------
    H              : (N_gen,) inertia constants [s]
    dampings       : (N_gen,) damping coefficients [pu]
    Xd_p           : (N_gen,) transient reactances [pu]
    Rs             : (N_gen,) stator resistances [pu]  — zero for classical model
    stator_matrices: (N_gen, 2, 2) inverse stator impedance matrices
    """
    N = len(params['system']['gen_buses_0indexed'])
    _validate_generator_params(params, N)
    H        = np.array([params['generators'][f'gen_{i+1}']['H_sec']       for i in range(N)])
    dampings = np.array([params['generators'][f'gen_{i+1}']['D_pu']        for i in range(N)])
    Xd_p     = np.array([params['generators'][f'gen_{i+1}']['Xd_prime_pu'] for i in range(N)])
    Rs       = np.zeros(N)

    stator_matrices = np.zeros((N, 2, 2))
    for i in range(N):
        stator_matrix = np.array([[Rs[i],   -Xd_p[i]],
                                  [Xd_p[i],  Rs[i]  ]], dtype=np.float64)
        stator_matrices[i] = np.linalg.inv(stator_matrix)

    return H, dampings, Xd_p, Rs, stator_matrices


# ==============================================================
# Machine model
# ==============================================================

class Machine_Models:
    """
    ω convention: absolute per-unit (synchronous speed = 1.0 pu).

        dδ/dt = (ω − 1) · 2π · f₀
        dω/dt = [Pm − Pe − D·(ω − 1)] / (2H)
    """

    def __init__(self, sys_freq, mdamping, minertia, Eq_prime_const, Ed_prime_const):
        self.freq           = sys_freq
        self.m_damping_vec  = mdamping
        self.m_inertia_vec  = minertia
        self.Eq_prime_const = Eq_prime_const
        self.Ed_prime_const = Ed_prime_const

    def return_methods_mapping(self):
        return {"classical": "classical_second_order_machine"}

    def set_pg_pf(self, pg_pf: torch.Tensor):
        self.pg_pf = pg_pf

    def classical_second_order_machine(self, diff_states, alg_states, no_machine):
        """
        Classical second-order machine model in absolute-ω convention.

        WARNING: ODE-vs-DAE consistency assumes Ed'/Eq' remain constant.
        Switching the DAE to a higher-order model with transient EMF dynamics
        requires updating the reduced ODE model as well.
        """
        delta, omega = diff_states
        Id, Iq, *_   = alg_states
        Eq_prime = self.Eq_prime_const[no_machine]
        Ed_prime = self.Ed_prime_const[no_machine]

        d_delta = (omega - 1.0) * 2 * torch.pi * self.freq

        Pe      = Ed_prime * Id + Eq_prime * Iq
        d_omega = (self.pg_pf[no_machine] - Pe
                   - self.m_damping_vec[no_machine] * (omega - 1.0)
                   ) / (2 * self.m_inertia_vec[no_machine])

        return torch.stack([d_delta, d_omega])


# ==============================================================
# Contingency classes
# ==============================================================

class Contingency(ABC):
    @abstractmethod
    def update(self, obj, **kwargs): pass

class Generation_Fault(Contingency):
    def update(self, obj, **kwargs):
        ind         = kwargs["ind"]
        f_magnitude = kwargs["f_magnitude"]
        obj.pg_pf_re[ind] += float(f_magnitude)
        obj.machine_class.set_pg_pf(obj.pg_pf_re)

class Load_Fault(Contingency):
    def update(self, obj, **kwargs):
        ind         = kwargs["ind"]
        f_magnitude = kwargs["f_magnitude"]
        obj.Yadmittance[ind, ind] += f_magnitude

class Topology_Change(Contingency):
    def update(self, obj, **kwargs):
        ind_s = kwargs["ind_s"]
        ind_r = kwargs["ind_r"]
        line_admittance = obj.Yadmittance[ind_r, ind_s]
        obj.Yadmittance[ind_r, ind_s] = 0.
        obj.Yadmittance[ind_s, ind_r] = 0.
        obj.Yadmittance[ind_r, ind_r] += line_admittance
        obj.Yadmittance[ind_s, ind_s] += line_admittance

def contingency_compiler(type_f, time, magnitude, location):
    contingency_map = {"gen": "Generation_Fault", "load": "Load_Fault",
                       "topology": "Topology_Change"}
    if type_f == "none":
        return None, None
    if type_f not in contingency_map:
        raise ValueError(f"Fault type '{type_f}' not in {list(contingency_map)}")
    module_name       = sys.modules[__name__]
    contingency_class = getattr(module_name, contingency_map[type_f])
    contingency_info  = {"fault_type": type_f, "fault_time": time,
                         "fault_magnitude": magnitude, "fault_location": location}
    return contingency_class, contingency_info


# ==============================================================
# DAE solver
# ==============================================================

def _classify_admittance_islands(
        Y_adm: np.ndarray,
        gen_indices,
) -> tuple[list[int], list[list[int]]]:
    """Classify passive and generator-containing network components.

    Connectivity is determined from the off-diagonal entries of the raw bus
    admittance matrix, before constant-impedance loads are absorbed into its
    diagonal.  A component without a generator has no voltage source after it
    is disconnected from the energized network; its buses are therefore
    de-energized.  Multiple generator-containing components are returned so
    callers can reject unsupported generator islanding explicitly.
    """
    Y_adm = np.asarray(Y_adm, dtype=np.complex128)
    if Y_adm.ndim != 2 or Y_adm.shape[0] != Y_adm.shape[1]:
        raise ValueError("Y_adm must be a square matrix.")

    n_buses = Y_adm.shape[0]
    generator_buses = {int(i) for i in np.asarray(gen_indices).reshape(-1)}
    if any(i < 0 or i >= n_buses for i in generator_buses):
        raise ValueError("Generator-bus index outside Y_adm.")

    scale = max(1.0, float(np.max(np.abs(Y_adm))))
    edge_tol = 1e-12 * scale
    adjacency = ((np.abs(Y_adm) > edge_tol)
                 | (np.abs(Y_adm.T) > edge_tol))
    np.fill_diagonal(adjacency, False)

    components: list[list[int]] = []
    visited = np.zeros(n_buses, dtype=bool)
    for start in range(n_buses):
        if visited[start]:
            continue
        component = []
        stack = [start]
        visited[start] = True
        while stack:
            bus = stack.pop()
            component.append(bus)
            for neighbour in np.flatnonzero(adjacency[bus]):
                neighbour = int(neighbour)
                if not visited[neighbour]:
                    visited[neighbour] = True
                    stack.append(neighbour)
        components.append(sorted(component))

    passive_buses: list[int] = []
    generator_components: list[list[int]] = []
    for component in components:
        if generator_buses.intersection(component):
            generator_components.append(component)
        else:
            passive_buses.extend(component)
    return sorted(passive_buses), generator_components

class Trapezoidal_dae_multitimestep():
    def __init__(self, stator_clear_matrices, Y_adm, pg_pf_re, gen_indices,
                 pl_pf, V_lf, ini_cond,
                 Eq_prime_const, Ed_prime_const,
                 t_final, step_size, integration_scheme):
        torch.set_default_dtype(torch.float64)
        self.t_final       = torch.tensor(t_final, dtype=torch.float64)
        self.step_size     = torch.tensor(step_size, dtype=torch.float64)
        self.initial_state = torch.tensor(ini_cond, dtype=torch.float64)
        self.no_variables  = self.initial_state.shape[0]
        self.stator_clear_matrices = torch.tensor(stator_clear_matrices, dtype=torch.float64)

        passive_buses, generator_components = _classify_admittance_islands(
            Y_adm, gen_indices)
        if len(generator_components) > 1:
            formatted = [[bus + 1 for bus in component]
                         for component in generator_components]
            raise ValueError(
                "DAE topology creates multiple generator-containing islands; "
                f"this configuration is unsupported. Components: {formatted}"
            )
        self.deenergized_bus_indices = torch.tensor(
            passive_buses, dtype=torch.int64)

        # Constant-impedance load absorption (uses pre-fault V_lf)
        Y_adm_ci = Y_adm.copy()
        n_buses  = Y_adm.shape[0]
        pl_pf_np = np.array(pl_pf) if not isinstance(pl_pf, np.ndarray) else pl_pf
        for k in range(n_buses):
            if abs(pl_pf_np[k]) > 1e-10:
                Y_adm_ci[k, k] += np.conj(pl_pf_np[k]) / (abs(V_lf[k]) ** 2)

        self.Yadmittance  = torch.tensor(Y_adm_ci, dtype=torch.complex128)
        self.no_buses_sys = self.Yadmittance.shape[0]
        self.pg_pf_re     = torch.tensor(pg_pf_re, dtype=torch.float64)
        self.gen_indices  = torch.tensor(gen_indices, dtype=torch.int)
        self.no_gens      = self.gen_indices.shape[0]

        self.Eq_prime_const = torch.tensor(Eq_prime_const, dtype=torch.float64)
        self.Ed_prime_const = torch.tensor(Ed_prime_const, dtype=torch.float64)

        self.assign_vars_value()
        self.pl_pf = torch.zeros(n_buses, dtype=torch.complex128)
        self.integration_scheme = integration_scheme
        self.cntgcy_sim = False

    def upload_dynamic_model(self, generic_machine_model, selected_model, models_mapping):
        method_name = models_mapping.get(selected_model)
        if method_name is None:
            return generic_machine_model.fallback()
        self.machine_function = getattr(generic_machine_model, method_name, None)
        if self.machine_function is None:
            return generic_machine_model.fallback()
        self.machine_class = generic_machine_model
        self.set_active_generation_machines()

    def set_active_generation_machines(self):
        self.machine_class.set_pg_pf(self.pg_pf_re)

    @torch.enable_grad()
    def trapezoidal_rule_func(self, ini_dif_states, next_dif_states,
                               ini_alg_states, next_alg_states, func, no_machine):
        d_state_0 = func(ini_dif_states, ini_alg_states, no_machine)
        d_state_1 = func(next_dif_states, next_alg_states, no_machine)
        return next_dif_states - ini_dif_states - 0.5 * self.step_size * (d_state_0 + d_state_1)

    def rk_integration_scheme(self, ini_dif_states, next_dif_states,
                               ini_alg_states, next_alg_states, func, no_machine):
        return self.trapezoidal_rule_func(ini_dif_states, next_dif_states,
                                          ini_alg_states, next_alg_states, func, no_machine)

    def machine_stator_equations(self, next_dif_states, next_alg_states, no_machine):
        delta, *_ = next_dif_states
        I_d, I_q, Vm, Theta = next_alg_states
        Eq_prime = self.Eq_prime_const[no_machine]
        Ed_prime = self.Ed_prime_const[no_machine]
        voltage_vector  = torch.stack([Ed_prime - Vm * torch.sin(delta - Theta),
                                       Eq_prime - Vm * torch.cos(delta - Theta)])
        stator_currents = torch.matmul(self.stator_clear_matrices[no_machine], voltage_vector)
        return torch.stack([I_d - stator_currents[0], I_q - stator_currents[1]])

    def update_sys_angles(self, states):
        return states

    def assign_vars_value(self):
        self.dif_states_indices = torch.zeros((self.no_gens, 2), dtype=torch.int32)
        for i in range(self.no_gens):
            self.dif_states_indices[i] = torch.arange(i * 2, i * 2 + 2)

        self.alg_states_indices = torch.zeros((self.no_gens, 4), dtype=torch.int32)
        for i in range(self.no_gens):
            self.alg_states_indices[i] = torch.tensor([
                self.no_gens * 2 + i * 2,
                self.no_gens * 2 + i * 2 + 1,
                self.no_gens * 4 + self.gen_indices[i] * 2,
                self.no_gens * 4 + self.gen_indices[i] * 2 + 1
            ])

        self.currents_d_axis = torch.zeros(self.no_gens, dtype=torch.int32)
        self.currents_q_axis = torch.zeros(self.no_gens, dtype=torch.int32)
        self.deltas_local_rs = torch.zeros(self.no_gens, dtype=torch.int32)
        for i in range(self.no_gens):
            self.currents_d_axis[i] = self.no_gens * 2 + i * 2
            self.currents_q_axis[i] = self.no_gens * 2 + i * 2 + 1
            self.deltas_local_rs[i] = i * 2

        self.Vm_indices    = torch.zeros(self.no_buses_sys, dtype=torch.int32)
        self.Theta_indices = torch.zeros(self.no_buses_sys, dtype=torch.int32)
        for i in range(self.no_buses_sys):
            self.Vm_indices[i]    = self.no_gens * 4 + i * 2
            self.Theta_indices[i] = self.no_gens * 4 + i * 2 + 1

    def update_function_pure_physics(self, states_x0, states_x1):
        results_final = torch.zeros(self.no_variables)

        for no_mac in range(self.no_gens):
            dif_var_ini_m = states_x0[self.dif_states_indices[no_mac]]
            alg_var_ini_m = states_x0[self.alg_states_indices[no_mac][:-1]]
            dif_var_new_m = states_x1[self.dif_states_indices[no_mac]]
            alg_var_new_m = states_x1[self.alg_states_indices[no_mac]]

            results_final[self.dif_states_indices[no_mac]] = self.rk_integration_scheme(
                dif_var_ini_m, dif_var_new_m, alg_var_ini_m, alg_var_new_m,
                self.machine_function, no_mac)
            results_final[self.alg_states_indices[no_mac][:2]] = self.machine_stator_equations(
                dif_var_new_m, alg_var_new_m, no_mac)

        complex_vm   = states_x1[self.Vm_indices] * torch.exp(1j * states_x1[self.Theta_indices])
        currents_net = torch.matmul(self.Yadmittance, complex_vm)

        generator_currents = ((states_x1[self.currents_d_axis] + 1j * states_x1[self.currents_q_axis])
                              * torch.exp(1j * (states_x1[self.deltas_local_rs] - torch.pi / 2)))

        load_currents = torch.zeros(self.no_buses_sys, dtype=torch.complex128)
        gen_currents  = torch.zeros(self.no_buses_sys, dtype=torch.complex128)
        gen_currents[self.gen_indices] = generator_currents
        total_currents = gen_currents - load_currents - currents_net

        results_final[self.Vm_indices]    = torch.real(total_currents)
        results_final[self.Theta_indices] = torch.imag(total_currents)

        # A passive island has no voltage source.  Its physical solution is
        # de-energized (V=0), while its polar angle is otherwise undefined.
        # Replacing the two KCL rows by V=0 and theta=0 removes that harmless
        # gauge singularity without changing the energized network equations.
        if self.deenergized_bus_indices.numel() > 0:
            vm_indices = self.Vm_indices[self.deenergized_bus_indices]
            theta_indices = self.Theta_indices[self.deenergized_bus_indices]
            results_final[vm_indices] = states_x1[vm_indices]
            results_final[theta_indices] = states_x1[theta_indices]
        return results_final

    def trapezoidal_method(self, states_x0):
        states_x1          = states_x0.detach().clone()
        it_count           = 0
        residual_iteration = torch.ones(self.no_variables, dtype=torch.float64)
        num_max_iterations = 15
        tolerance_newton   = torch.tensor(1e-8, dtype=torch.float64)

        def wrapped_update_function(states_x1):
            return self.update_function_pure_physics(states_x0, states_x1)

        while (torch.max(torch.abs(residual_iteration)) > tolerance_newton
               and it_count < num_max_iterations):
            states_x1.requires_grad_(True)
            jacobian_matrix    = jacobian(wrapped_update_function, states_x1)
            states_x1.requires_grad_(False)
            residual_iteration = self.update_function_pure_physics(states_x0, states_x1)
            with torch.no_grad():
                x_increment = torch.linalg.solve(
                    jacobian_matrix, -residual_iteration)
                states_x1  += x_increment
            it_count += 1

        final_residual = self.update_function_pure_physics(
            states_x0, states_x1).detach()
        final_residual_max = torch.max(torch.abs(final_residual))
        if (not torch.isfinite(final_residual_max)
                or final_residual_max > tolerance_newton):
            raise RuntimeError(
                "DAE Newton solve did not converge: "
                f"max residual={float(final_residual_max):.3e} after "
                f"{it_count} iterations."
            )

        states_x1 = self.update_sys_angles(states_x1)
        return states_x1

    def apply_contingency(self, contingency_class, contingency_information):
        if contingency_class is None or contingency_information is None:
            return
        self.cntgcy_sim      = True
        self.cntgcy_class    = contingency_class()
        self.cntgcy_time     = contingency_information["fault_time"]
        self.cntgcy_magn     = contingency_information["fault_magnitude"]
        self.cntgcy_location = contingency_information["fault_location"]

    def iterations_trapezoidal(self):
        n_intervals = int(torch.round(self.t_final / self.step_size).item())
        no_steps = n_intervals + 1

        if not self.cntgcy_sim:
            time_array   = torch.arange(no_steps) * self.step_size
            states_array = torch.zeros((no_steps, self.no_variables), dtype=torch.float64)
        else:
            step_dist    = int(torch.round(self.cntgcy_time / self.step_size).item())
            no_steps    += 1
            time_raw     = torch.arange(no_steps - 1) * self.step_size
            time_array   = torch.cat((time_raw[:step_dist + 1],
                                      time_raw[step_dist:step_dist + 1],
                                      time_raw[step_dist + 1:]))
            states_array = torch.zeros((no_steps, self.no_variables), dtype=torch.float64)

        states_array[0, :] = self.initial_state
        current_state      = self.initial_state

        for i in range(1, no_steps):
            if self.cntgcy_sim and i == step_dist + 1:
                self.cntgcy_class.update(self, ind=self.cntgcy_location,
                                          f_magnitude=self.cntgcy_magn)
                temp_step      = self.step_size
                self.step_size = torch.tensor(0.)
                next_state     = self.trapezoidal_method(current_state)
                self.step_size = temp_step
            else:
                next_state = self.trapezoidal_method(current_state)

            states_array[i, :] = next_state
            current_state      = next_state

        return time_array.numpy(), states_array.numpy()


# ==============================================================
# Power flow
# ==============================================================

def run_loadflow(Y, bus_params, N_bus, max_iter=50, tol=1e-9):
    Vm   = np.array([bus_params[f'bus_{i+1}']['vm_pu']   for i in range(N_bus)])
    Va   = np.array([bus_params[f'bus_{i+1}']['va_rad']  for i in range(N_bus)])
    Psch = np.array([bus_params[f'bus_{i+1}']['pg_pu']   for i in range(N_bus)]) \
         - np.array([bus_params[f'bus_{i+1}']['pl_pu']   for i in range(N_bus)])
    Qsch = np.array([bus_params[f'bus_{i+1}']['qg_pu']   for i in range(N_bus)]) \
         - np.array([bus_params[f'bus_{i+1}']['ql_pu']   for i in range(N_bus)])
    bt   = np.array([bus_params[f'bus_{i+1}']['bus_type'] for i in range(N_bus)])
    pq   = [i for i in range(N_bus) if bt[i] == 3]
    pv   = [i for i in range(N_bus) if bt[i] == 2]
    ns   = pv + pq
    converged = False
    for _ in range(max_iter):
        V  = Vm * np.exp(1j * Va)
        Sc = V * np.conj(Y @ V)
        dP = Psch[ns] - Sc.real[ns]
        dQ = Qsch[pq] - Sc.imag[pq]
        mismatch = np.max(np.abs(np.concatenate([dP, dQ])))
        if mismatch < tol:
            converged = True
            break
        I    = Y @ V
        dVm  = np.diag(V);  dI = np.diag(I);  dVn = np.diag(V / np.abs(V))
        dSth = 1j * dVm @ np.conj(dI - Y @ dVm)
        dSV  = dVm @ np.conj(Y @ dVn) + np.conj(dI) @ dVn
        J    = np.block([[dSth.real[np.ix_(ns, ns)], dSV.real[np.ix_(ns, pq)]],
                         [dSth.imag[np.ix_(pq, ns)], dSV.imag[np.ix_(pq, pq)]]])
        dx   = np.linalg.solve(J, np.concatenate([dP, dQ]))
        Va[ns] += dx[:len(ns)]
        Vm[pq] += dx[len(ns):]
    if not converged:
        print(f"WARNING: DAE loadflow reached max_iter={max_iter} with mismatch={mismatch:.3e}")
    V_lf = Vm * np.exp(1j * Va)
    S_lf = V_lf * np.conj(Y @ V_lf)
    return V_lf, S_lf


# ==============================================================
# Single-stage simulation runner
# ==============================================================

def run_dae_simulation(fault_type, fault_loc, fault_mag,
                       params: dict,
                       fault_time=0.2, sim_end_time=2.0,
                       time_step=0.01,
                       custom_initial_state=None,
                       Y_adm_override=None,
                       Y_adm_fault=None):
    """
    Run one stage of the DAE simulation.

    ω convention: absolute per-unit (equilibrium = 1.0 pu).

    Parameters
    ----------
    fault_type : str
        "none" | "gen" | "load" | "topology"
    fault_loc : int
        For "gen"  : generator index (0-indexed in gen_buses array).
        For "load" : global bus index in the full Y_bus (0-indexed).
    fault_mag : float | complex
    params : dict
        Raw JSON parameters.
    fault_time : float
        Time at which the contingency is applied [s].
    sim_end_time : float
        End time of this simulation stage [s].
    time_step : float
        Trapezoidal integration step [s].  Keep this aligned with FaultConfig.dt
        when comparing ODE and DAE trajectories.
    custom_initial_state : array-like | None
        Override IC for multi-stage simulations.
    Y_adm_override : ndarray (n_bus, n_bus) complex | None
        When given, the solver integrates on this network for the full
        duration of this call.  Load-flow and ICs still use original Y_bus.
        Used for: post-fault stage (stage 2) with a modified network.
    Y_adm_fault : ndarray (n_bus, n_bus) complex | None
        Same effect as Y_adm_override but semantically named for the
        fault-on stage.  If both are given, Y_adm_fault takes precedence.
    """
    sd               = get_system_data(params)
    Y_adm            = sd['Y_adm']       # original admittance matrix
    N_bus            = sd['N_bus']
    N_gen            = sd['N_gen']
    Xdp              = sd['Xdp']
    machine_buses_py = sd['machine_buses']
    sl_array         = sd['pl_ini'] + 1j * sd['ql_ini']

    # Load flow always uses original Y_bus → correct pre-fault operating point
    V_lf_all, S_lf_all = run_loadflow(Y_adm, sd['bus_params'], N_bus)
    final_volt_magn     = np.abs(V_lf_all)
    final_volt_angle    = np.angle(V_lf_all)
    final_active_p      = S_lf_all.real
    final_reactive_p    = S_lf_all.imag
    V_lf                = V_lf_all

    H, dampings, Xd_p, Rs, stator_matrices = get_machine_params(params)

    voltages_machines = V_lf[machine_buses_py]
    # Network power flow returns net bus injection S_net = S_gen - S_load.
    # Machine currents and mechanical input must use generator output S_gen.
    # The IEEE 14- and 30-bus cases have loads on PV buses, so the load must
    # be added back to obtain the generator output.
    powers_machines_p = final_active_p[machine_buses_py] + sd['pl_ini'][machine_buses_py]
    powers_machines_q = final_reactive_p[machine_buses_py] + sd['ql_ini'][machine_buses_py]

    Ig_ic      = np.conj(powers_machines_p + 1j * powers_machines_q) / np.conj(voltages_machines)
    E_prime_ic = voltages_machines + 1j * Xdp * Ig_ic
    delta0_ic  = np.angle(E_prime_ic)

    # ω initial condition is 1.0 (absolute pu)
    omega0_ic  = np.ones(N_gen)

    Id_Iq_complex = Ig_ic * np.exp(-1j * (delta0_ic - np.pi / 2))
    Id_ic = np.real(Id_Iq_complex)
    Iq_ic = np.imag(Id_Iq_complex)
    Vd_ic = np.real(voltages_machines * np.exp(-1j * (delta0_ic - np.pi / 2)))
    Vq_ic = np.imag(voltages_machines * np.exp(-1j * (delta0_ic - np.pi / 2)))

    Eq_prime_const = Vq_ic + Xd_p * Id_ic
    Ed_prime_const = Vd_ic - Xd_p * Iq_ic
    tm_array       = Ed_prime_const * Id_ic + Eq_prime_const * Iq_ic

    dif_vars_ini = np.zeros(N_gen * 2)
    alg_vars_ini = np.zeros(N_gen * 2)
    for i in range(N_gen):
        dif_vars_ini[i * 2]     = delta0_ic[i]
        dif_vars_ini[i * 2 + 1] = omega0_ic[i]
        alg_vars_ini[i * 2]     = Id_ic[i]
        alg_vars_ini[i * 2 + 1] = Iq_ic[i]

    if custom_initial_state is not None:
        sim_variables = custom_initial_state.copy()
    else:
        ini_cond_sim              = np.concatenate([dif_vars_ini, alg_vars_ini])
        voltage_angle_intercalats = np.ravel(np.column_stack((final_volt_magn, final_volt_angle)))
        sim_variables             = np.concatenate([ini_cond_sim, voltage_angle_intercalats])

    machine_model = Machine_Models(sd['frequency_hz'], dampings, H, Eq_prime_const, Ed_prime_const)
    methods_map   = machine_model.return_methods_mapping()

    contingency_lib, contingency_info = contingency_compiler(
        fault_type, fault_time, fault_mag, fault_loc)

    # Determine which Y_adm the solver integrates on.
    # Priority:  Y_adm_fault  >  Y_adm_override  >  original Y_adm
    if Y_adm_fault is not None:
        Y_adm_for_solver = Y_adm_fault
    elif Y_adm_override is not None:
        Y_adm_for_solver = Y_adm_override
    else:
        Y_adm_for_solver = Y_adm

    solver = Trapezoidal_dae_multitimestep(
        stator_matrices, Y_adm_for_solver, tm_array, machine_buses_py,
        sl_array, V_lf,
        sim_variables, Eq_prime_const, Ed_prime_const,
        sim_end_time, time_step, "trapezoidal")

    solver.upload_dynamic_model(machine_model, "classical", methods_map)
    solver.apply_contingency(contingency_lib, contingency_info)
    time_array, states_array = solver.iterations_trapezoidal()

    # Remove duplicate point inserted at fault application
    if contingency_lib is not None:
        step_dist = int(round(fault_time / time_step))
        dup_idx   = step_dist + 1
        keep      = np.ones(len(time_array), dtype=bool)
        keep[dup_idx] = False
        time_array   = time_array[keep]
        states_array = states_array[keep]

    return {
        'time'           : time_array,
        'full_states'    : states_array,
        'machine_buses'  : machine_buses_py,
        'Eq_prime'       : Eq_prime_const,
        'Ed_prime'       : Ed_prime_const,
        'V_lf'           : V_lf,
        'tm_array'       : tm_array,
        'sl_array'       : sl_array,
        'stator_matrices': stator_matrices,
        'H'              : H,
        'dampings'       : dampings,
    }


# ==============================================================
# Internal algebraic correction helper
# ==============================================================

def _algebraic_correction(faulted_state: np.ndarray,
                           Y_adm_cleared: np.ndarray,
                           stage_result: dict,
                           params: dict,
                           time_step: float = 0.01) -> np.ndarray:
    """
    Enforce KCL on the next-stage network at an instantaneous switching
    event using a zero-step trapezoidal solve (no time advance, only
    algebraic correction of voltage/current variables).

    Parameters
    ----------
    faulted_state : ndarray
        Full DAE state vector at the end of the current stage.
    Y_adm_cleared : ndarray
        Admittance matrix for the next stage (n_bus × n_bus).
    stage_result : dict
        Return value from run_dae_simulation for the current stage.
        Provides V_lf, sl_array, tm_array, Eq/Ed prime, H, dampings,
        stator_matrices — all taken from the original load-flow so that
        load absorption uses the correct pre-fault voltage magnitudes.
    params : dict
        Raw JSON parameters.
    time_step : float
        Step size used to configure solver dimensions/timing before the
        zero-step algebraic correction.

    Returns
    -------
    corrected_state_np : ndarray
        Algebraically corrected state vector, ready as IC for the next stage.
    """
    sd       = get_system_data(params)
    V_lf     = stage_result['V_lf']
    sl_array = stage_result['sl_array']
    tm_array = stage_result['tm_array']
    Eq_prime = stage_result['Eq_prime']
    Ed_prime = stage_result['Ed_prime']
    H        = stage_result['H']
    dampings = stage_result['dampings']
    stator_matrices = stage_result['stator_matrices']

    solver_clean = Trapezoidal_dae_multitimestep(
        stator_matrices, Y_adm_cleared, tm_array, sd['machine_buses'],
        sl_array, V_lf,
        faulted_state, Eq_prime, Ed_prime,
        time_step, time_step, "trapezoidal")

    machine_model = Machine_Models(sd['frequency_hz'], dampings, H, Eq_prime, Ed_prime)
    solver_clean.upload_dynamic_model(machine_model, "classical",
                                      machine_model.return_methods_mapping())

    current_state          = torch.tensor(faulted_state, dtype=torch.float64)
    solver_clean.step_size = torch.tensor(0.0, dtype=torch.float64)
    corrected_state        = solver_clean.trapezoidal_method(current_state)
    return corrected_state.detach().numpy()


# ==============================================================
# Multi-stage simulation with fault clearing
# ==============================================================

def _require_event_grid_aligned(value: float, time_step: float, name: str, *, atol: float = 1e-9) -> None:
    if time_step <= 0.0:
        raise ValueError(f"time_step must be positive, got {time_step}.")
    scaled = float(value) / float(time_step)
    if abs(scaled - round(scaled)) > atol:
        nearest = round(scaled) * float(time_step)
        raise ValueError(
            f"{name}={float(value):.12g} is not aligned with "
            f"time_step={float(time_step):.12g}; nearest grid value is "
            f"{nearest:.12g}."
        )


def run_dae_with_clearing(fault_type, fault_loc, fault_mag,
                          params: dict,
                          fault_time=0.2, clear_time=1.2, total_time=2.0,
                          time_step=0.01,
                          Y_bus_post=None,
                          Y_adm_fault=None):
    """
    Run a simulation with fault application at fault_time and clearing at
    clear_time.

    Two paths are implemented depending on whether Y_adm_fault is provided:

    ── Path A: standard contingency (Y_adm_fault is None) ──────────────────
    Used for fault_type ∈ {0, 1, 2, 3}.  Two integration stages:

      Stage 1  [0, clear_time]        : contingency applied at fault_time
      Stage 2  [clear_time, total_time]: cleared network

    ── Path B: line fault via Y_adm_fault (Y_adm_fault is not None) ────────
    Used for fault_type=4.

    The pre-fault interval is integrated on the original network, matching
    the ODE's three-segment structure exactly:

      Stage 0  [0, fault_time]          : original network (no fault)
      ── algebraic correction at fault_time ──
      Stage 1  [fault_time, clear_time] : faulted network (Y_adm_fault)
      ── algebraic correction at clear_time ──
      Stage 2  [clear_time, total_time] : cleared network (Y_adm_cleared)

    Parameters
    ----------
    fault_type : str
        "none" | "gen" | "load".
        For fault_type=4 callers pass "none" and supply Y_adm_fault.
    fault_loc : int
        Global bus index or generator index, depending on fault_type.
    fault_mag : float | complex
        Fault magnitude (0 for line faults injected via Y_adm_fault).
    params : dict
        Raw JSON parameters.
    fault_time : float
        Fault application time [s].
    clear_time : float
        Fault clearing time [s].
    total_time : float
        End of simulation [s].
    time_step : float
        Trapezoidal integration step [s].  Should usually be FaultConfig.dt.
    Y_bus_post : ndarray (n_bus, n_bus) complex | None
        Post-fault admittance matrix for stage 2.
          None                   → "restore" (use original Y_adm)
          line-removed matrix    → "remove_line"
          multi-line-removed     → "trip_fault_bus_lines"
    Y_adm_fault : ndarray (n_bus, n_bus) complex | None
        Faulted admittance matrix for the fault-on stage.
        When provided, triggers the 3-stage line-fault path (Path B).
        Should be built with include_loads=False (DAE absorbs loads internally).

    Returns
    -------
    dict with keys: 'time', 'full_states', 'machine_buses', 'Eq_prime', 'Ed_prime'
    """
    _require_event_grid_aligned(fault_time, time_step, "fault_time")
    _require_event_grid_aligned(clear_time, time_step, "clear_time")
    _require_event_grid_aligned(total_time, time_step, "total_time")

    sd             = get_system_data(params)
    Y_adm_original = sd['Y_adm']

    # Determine post-fault (cleared) network
    Y_adm_cleared = Y_bus_post if Y_bus_post is not None else Y_adm_original

    # ══════════════════════════════════════════════════════
    # Path B — 3-stage line fault path
    # ══════════════════════════════════════════════════════
    if Y_adm_fault is not None:
        # ── Stage 0: pre-fault [0, fault_time], original network ──
        data0 = run_dae_simulation(
            'none', fault_loc, 0.0,
            params       = params,
            fault_time   = 0.0,
            sim_end_time = fault_time,
            time_step    = time_step,
            # No Y_adm_override: use the original network
        )
        prefault_end_state = data0['full_states'][-1, :].copy()

        # ── Algebraic correction: original → faulted network ──
        corrected_at_fault = _algebraic_correction(
            prefault_end_state, Y_adm_fault, data0, params, time_step=time_step)

        # ── Stage 1: fault-on [fault_time, clear_time], faulted network ──
        fault_duration = clear_time - fault_time
        data1 = run_dae_simulation(
            'none', fault_loc, 0.0,
            params               = params,
            fault_time           = 0.0,
            sim_end_time         = fault_duration,
            time_step            = time_step,
            custom_initial_state = corrected_at_fault,
            Y_adm_override       = Y_adm_fault,
        )
        faulted_end_state = data1['full_states'][-1, :].copy()

        # ── Algebraic correction: faulted → cleared network ──
        corrected_at_clear = _algebraic_correction(
            faulted_end_state, Y_adm_cleared, data1, params, time_step=time_step)

        # ── Stage 2: post-fault [clear_time, total_time], cleared network ──
        remaining_time = total_time - clear_time
        data2 = run_dae_simulation(
            'none', fault_loc, 0.0,
            params               = params,
            fault_time           = 0.0,
            sim_end_time         = remaining_time,
            time_step            = time_step,
            custom_initial_state = corrected_at_clear,
            Y_adm_override       = Y_adm_cleared,
        )

        # ── Stitch all three stages ──
        # data0: t ∈ [0, fault_time]
        # data1: t ∈ [0, fault_duration]  → shift by fault_time
        # data2: t ∈ [0, remaining_time]  → shift by clear_time
        stage1_time_shifted = data1['time'][1:] + fault_time
        stage2_time_shifted = data2['time'][1:] + clear_time

        full_time   = np.concatenate([data0['time'],
                                      stage1_time_shifted,
                                      stage2_time_shifted])
        full_states = np.concatenate([data0['full_states'],
                                      data1['full_states'][1:],
                                      data2['full_states'][1:]])

        torch.set_default_dtype(torch.float32)

        return {
            'time'         : full_time,
            'full_states'  : full_states,
            'machine_buses': data0['machine_buses'],
            'Eq_prime'     : data0['Eq_prime'],
            'Ed_prime'     : data0['Ed_prime'],
        }

    # ══════════════════════════════════════════════════════
    # Path A — standard 2-stage contingency path (unchanged)
    # ══════════════════════════════════════════════════════
    # Stage 1: t ∈ [0, clear_time], contingency applied at fault_time
    data1 = run_dae_simulation(
        fault_type, fault_loc, fault_mag,
        params       = params,
        fault_time   = fault_time,
        sim_end_time = clear_time,
        time_step    = time_step,
        # Y_adm_fault is None here, so solver uses original Y_adm
    )
    faulted_state = data1['full_states'][-1, :].copy()

    # Algebraic correction at clearing instant
    corrected_state_np = _algebraic_correction(
        faulted_state, Y_adm_cleared, data1, params, time_step=time_step)

    # Stage 2: t ∈ [0, remaining_time] on cleared network
    remaining_time = total_time - clear_time
    data2 = run_dae_simulation(
        'none', fault_loc, 0.0,
        params               = params,
        fault_time           = 0.0,
        sim_end_time         = remaining_time,
        time_step            = time_step,
        custom_initial_state = corrected_state_np,
        Y_adm_override       = Y_adm_cleared,
    )

    # Stitch trajectories
    stage2_time_shifted = data2['time'][1:] + clear_time
    full_time   = np.concatenate([data1['time'], stage2_time_shifted])
    full_states = np.concatenate([data1['full_states'], data2['full_states'][1:]])

    torch.set_default_dtype(torch.float32)

    return {
        'time'         : full_time,
        'full_states'  : full_states,
        'machine_buses': data1['machine_buses'],
        'Eq_prime'     : data1['Eq_prime'],
        'Ed_prime'     : data1['Ed_prime'],
    }

import numpy as np

class TES_Simulator:
    def __init__(self, params):
        self.p = params.copy()
        
        # --- Geometry & Grid ---
        self.nx = int(self.p.get("nx", 50))
        self.L = float(self.p["tank_height"])
        self.dx = float(self.L) / (self.nx - 1)
        
        # Calculate Cross-Sectional Area (for velocity calculation)
        r = float(self.p["tank_diameter"]) / 2.0
        self.area = np.pi * (r ** 2)

        # --- Initialization ---
        # T represents the effective temperature of the PCM/Fluid mix at that slice
        self.T = np.ones(self.nx, dtype=float) * float(self.p["initial_pcm_temperature"])

        # --- Stability Calculation (CFL + Fourier) ---
        # 1. Diffusion limit (Fourier number)
        k = float(self.p.get("pcm_thermal_conductivity_k", 0.5))
        rho = max(1e-6, float(self.p.get("pcm_density", 700)))
        cp = max(1.0, float(self.p.get("pcm_specific_heat_cp", 1500)))
        alpha = k / (rho * cp)
        dt_diffusion = (self.dx ** 2) / (2.0 * max(alpha, 1e-12))

        # 2. Advection limit (CFL Condition) - NEW!
        m_dot = float(self.p["mass_flow_rate"])
        # Effective velocity: u = mass_flow / (density * Area)
        # Note: We use PCM density as a proxy for the effective medium density here 
        # to keep inputs simple, or you can add a 'fluid_density' param.
        self.u_velocity = m_dot / (rho * self.area)
        
        if self.u_velocity > 1e-9:
            dt_advection = self.dx / self.u_velocity
        else:
            dt_advection = float('inf')

        # Select safe dt
        stability_dt = min(dt_diffusion, dt_advection)
        user_dt = float(self.p.get("dt", 1.0))
        
        # Apply safety factor (0.9)
        self.dt = min(user_dt, 0.9 * stability_dt)
        self.p["dt"] = self.dt 

        # Bounds
        self.T_min = float(self.p.get("min_temp", self.p["initial_pcm_temperature"] - 20.0))
        self.T_max = float(self.p.get("max_temp", self.p["inlet_temperature"] + 50.0))

    def effective_heat_capacity(self, T):
        """Vectorized effective cp per node (Apparent Heat Capacity Method)."""
        T = np.asarray(T, dtype=float)
        Tm = float(self.p["pcm_melting_temperature"])
        latent = float(self.p["pcm_latent_heat"])
        cp = float(self.p["pcm_specific_heat_cp"])
        melt_range = float(self.p.get("melt_range", 2.0))

        # Gaussian-like or Rectangular window for latent heat
        T_start = Tm - melt_range / 2.0
        T_end   = Tm + melt_range / 2.0

        cp_eff = np.full_like(T, cp, dtype=float)
        mask = (T > T_start) & (T < T_end)
        
        # Distribute latent heat over the melting range
        cp_eff[mask] = cp + (latent / melt_range)
        return cp_eff

    def step(self):
        """Explicit Upwind Scheme (Advection) + Central Difference (Diffusion)."""
        T = self.T
        T_new = T.copy()

        # Physics Parameters
        k = float(self.p["pcm_thermal_conductivity_k"])
        rho = float(self.p["pcm_density"])
        
        # Update Cp based on current temps (Phase Change Physics)
        cp_eff = self.effective_heat_capacity(T)
        
        # 1. Diffusion (Conduction) term: alpha * d2T/dx2
        alpha = k / (rho * cp_eff)
        diffusion = (alpha * self.dt / (self.dx ** 2)) * (np.roll(T, -1) - 2*T + np.roll(T, 1))
        
        # 2. Advection (Flow) term: -u * dT/dx (Upwind Scheme)
        # Heat enters from index 0, moves to index N
        advection_coeff = (self.u_velocity * self.dt) / self.dx
        advection = advection_coeff * (T - np.roll(T, 1))

        # Apply updates to INTERIOR nodes (1 to N-1)
        # Note: Upwind scheme looks at current (i) and previous (i-1)
        T_new[1:] = T[1:] - advection[1:] + diffusion[1:]

        # --- Boundary Conditions ---
        # Inlet (Dirichlet): Constant inlet temperature
        T_new[0] = float(self.p["inlet_temperature"])
        
        # Outlet (Neumann): Zero gradient (Insulated-like or just outflow)
        T_new[-1] = T_new[-2] 

        # Physical Constraints
        np.clip(T_new, self.T_min, self.T_max, out=T_new)
        
        self.T = T_new

    def compute_melt_fraction(self, T):
        Tm = float(self.p["pcm_melting_temperature"])
        melt_range = float(self.p.get("melt_range", 2.0))
        
        # Linear ramp from 0 to 1 over the melt range
        mf = (T - (Tm - melt_range/2)) / melt_range
        return np.clip(mf, 0.0, 1.0)

    def compute_stored_energy(self, T):
        # Energy relative to initial temp (0 reference)
        rho = float(self.p["pcm_density"])
        cp = float(self.p["pcm_specific_heat_cp"])
        latent = float(self.p["pcm_latent_heat"])
        initial_T = float(self.p["initial_pcm_temperature"])
        
        mf = self.compute_melt_fraction(T)
        sensible = rho * cp * (T - initial_T)
        latent_part = rho * latent * mf # volumetric energy density
        
        # Total energy in the tank (approximate integral)
        total_energy_joules = np.sum(sensible + latent_part) * self.area * self.dx
        return total_energy_joules

    def run(self):
        # Determine steps based on total time
        steps = int(self.p["simulation_time"] / self.dt)
        
        # To save memory, we don't save every single timestep if steps are huge
        # We save every Nth step to get ~100 frames total
        save_interval = max(1, steps // 100)
        
        history_T = []
        history_E = []
        history_MF = []

        try:
            for i in range(steps):
                self.step()
                
                if i % save_interval == 0:
                    history_T.append(self.T.copy())
                    history_E.append(self.compute_stored_energy(self.T))
                    history_MF.append(np.mean(self.compute_melt_fraction(self.T)))
            
            # Final check for charging time (first time MF > 0.95)
            # Use the recorded history to estimate
            mfs = np.array(history_MF)
            charged_idx = np.argmax(mfs > 0.95)
            charging_time = charged_idx * self.dt * save_interval if charged_idx > 0 else -1

            return {
                "temperature_profile": np.array(history_T), # Shape: (Time, Space)
                "melt_fraction": np.array(history_MF),      # Shape: (Time,)
                "stored_energy": np.array(history_E),       # Shape: (Time,)
                "charging_time": charging_time,
                "dt": self.dt,
                "failed": False
            }

        except Exception as e:
            return {"failed": True, "error": str(e)}
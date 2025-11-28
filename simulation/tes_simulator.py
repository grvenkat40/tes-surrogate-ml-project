"""
TES Simulation Engine (1D Heat Transfer + PCM Melting)
Description: This script generates synthetic TES data using a 1D finite-difference model.

"""
import numpy as np

class TES_Simulator:
    def __init__(self, params):
        self.p = params
        
        #simulation grid settings
        self.nx = 50  # number of spatial nodes
        self.L = self.p['tank_height']
        self.dx = self.L / (self.nx - 1)

        # temparature array
        self.T = np.ones(self.nx) * self.p['initial_pcm_temperature']

        k_max = self.p.get("pcm_thermal_conductivity_k", 0.5)
        rho_min = max(1e-6, self.p.get("pcm_density", 700))
        cp_min = max(1.0,self.p.get("pcm_specific_heat_cp", 1500))
        alpha_max = k_max / (rho_min * cp_min)

        stability_dt = (self.dx**2) / (2.0*max(alpha_max, 1e-12))
        user_dt = self.p.get("dt", 1.0)
        safe_dt = min(user_dt, 0.9, stability_dt)
        self.p['dt'] = float(safe_dt)

        if safe_dt < user_dt:
            print(f"[Sim] Reduced dt from {user_dt} to safe dt = {safe_dt:.4e} for stability (dx={self.dx:.4e}).")
        """
        params = {
            'inlet_temperature': ...,
            'mass_flow_rate': ...,
            'initial_pcm_temperature': ...,
            'pcm_density': ...,
            'pcm_specific_heat_cp': ...,
            'pcm_thermal_conductivity_k': ...,
            'pcm_latent_heat': ...,
            'pcm_melting_temperature': ...,
            'tank_height': ...,
            'tank_diameter': ...,
            'fin_length': ...,
            'number_of_fins': ...,
            'simulation_time': ...,
            'dt': ...
        }
        """
        
        
        

    def effective_heat_capacity(self, T):
        """PCM effective heat capacity method."""

        Tm = self.p["pcm_melting_temperature"]
        latent = self.p["pcm_latent_heat"]
        cp = self.p["pcm_specific_heat_cp"]

        melt_range = 2.0  # 2°C range around melting
        T_start = Tm - melt_range/2
        T_end = Tm + melt_range/2
        cp_eff = np.full_like(T, cp, dtype=float)
        mask = (T > T_start) & (T < T_end)
        cp_eff[mask] = cp + latent / melt_range
        return cp_eff

    def step(self):
        """Perform one stable time step (vectorized)."""
        T = self.T
        T_new = T.copy()

        k = self.p["pcm_thermal_conductivity_k"]
        rho = self.p["pcm_density"]
        cp_eff = self.effective_heat_capacity(T)  # array
        # avoid division by zero
        cp_eff = np.maximum(cp_eff, 1e-6)

        alpha = k / (rho * cp_eff)  # array of alpha per node

        # compute diffusion term (vectorized central difference)
        # for interior nodes:
        coeff = (self.p["dt"] / self.dx**2) * alpha
        # ensure coeff is not huge
        coeff = np.minimum(coeff, 0.5)  # conservative cap (helps stability)

        T_new[1:-1] = T[1:-1] + coeff[1:-1] * (T[2:] - 2.0 * T[1:-1] + T[:-2])

        # boundary conditions (Dirichlet at inlet, insulated at far end)
        T_new[0] = self.p["inlet_temperature"]
        T_new[-1] = T_new[-2]

        # clamp temperatures to a physical range to avoid runaway
        T_min = self.p.get("min_temp", self.p["initial_pcm_temperature"] - 100.0)
        T_max = self.p.get("max_temp", max(self.p["inlet_temperature"] + 500.0, 2000.0))
        np.clip(T_new, T_min, T_max, out=T_new)

        # detect nan/inf and handle gracefully
        if np.any(~np.isfinite(T_new)):
            # abort this sample run and flag it
            raise RuntimeError("Numerical instability: T_new contains NaN/Inf. Aborting this sample.")

        self.T = T_new
    
    "-----------------------------------------------------------------------------"

    def compute_melt_fraction(self, T):
        """Melt fraction strictly between 0 and 1."""
        Tm = self.p["pcm_melting_temperature"]
        melt_range = 2.0

        T_start = Tm - melt_range/2
        T_end = Tm + melt_range/2

        melt_fraction = np.zeros_like(T)

        # fully solid
        melt_fraction[T <= T_start] = 0.0

        # fully liquid
        melt_fraction[T >= T_end] = 1.0

        # mushy zone
        mask = (T > T_start) & (T < T_end)
        melt_fraction[mask] = (T[mask] - T_start) / melt_range

        return melt_fraction

        
    def compute_stored_enrgy(self, T):
        """Compute energy stored relative to initial temperature."""

        rho = self.p["pcm_density"]
        cp = self.p["pcm_specific_heat_cp"]
        latent = self.p["pcm_latent_heat"]
        initial_T  = self.p['initial_pcm_temperature']

        # sensible heat
        sensible = rho * cp * (T - initial_T)

        # latent heat portion
        melt_fraction = self.compute_melt_fraction(T)
        latent_part = latent * melt_fraction

        return sensible + melt_fraction
    
    def compute_charging_time(self, melt_curve):
        """Time when melt fraction reaches 95%"""
        for i, mf in enumerate(melt_curve):
            if mf >= 0.85:
                return i*self.p['dt']
        return None
    

    def run(self):
        """Run the full simulation."""

        time_steps = int(self.p["simulation_time"] / self.p['dt'])
        
        temperature_history = []
        melt_history = []
        energy_history = []

        try:
            for _ in range(time_steps):
                self.step()
                T = self.T.copy()

                # compute melt fraction at center node
                melt_fraction = np.mean(self.compute_melt_fraction(T))

                # compute stored energy for the whole rod
                stored_energy = np.sum(self.compute_stored_enrgy(T))

                temperature_history.append(T)
                melt_history.append(melt_fraction)
                energy_history.append(stored_energy)
        
            charging_time = self.compute_charging_time(np.array(melt_history))

            return {
                "temperature_curve" : np.array(temperature_history),
                "melt_fraction_curve" : np.array(melt_history),
                "stored_energy_curve" : np.array(energy_history),
                "charging_time" : charging_time,
                "failed" : False
            }
        except RuntimeError as e:
            return {
                "temperature_curve": np.array(temperature_history) if temperature_history else None,
                "melt_fraction_curve": np.array(melt_history) if melt_history else None,
                "stored_energy_curve": np.array(energy_history) if energy_history else None,
                "charging_time": None,
                "failed": True,
                "error": str(e)
            }
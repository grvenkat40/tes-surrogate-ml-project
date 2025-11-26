"""
TES Simulation Engine (1D Heat Transfer + PCM Melting)
Description: This script generates synthetic TES data using a 1D finite-difference model.

"""
import numpy as np

class TES_Simulator:
    def __init__(self, params):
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
        self.p = params
        
        #simulation grid settings
        self.nx = 50  # number of spatial nodes
        self.L = self.p['tank_height']
        self.dx = self.L / (self.nx - 1)

        # temparature array
        self.T = np.ones(self.nx) * self.p['initial_pcm_temperature']

    def effective_heat_capacity(self, T):
        """PCM effective heat capacity method."""

        melt_temp = self.p["pcm_melting_temperature"]
        latent = self.p["pcm_latent_heat"]
        cp = self.p["pcm_specific_heat_cp"]

        melt_range = 2.0  # 2°C range around melting
        if melt_temp - melt_range/2 <= T <= melt_temp + melt_range:
            cp_eff = cp + latent / melt_range
        else:
            cp_eff = cp
        return cp_eff

    def step(self):
        T_new = self.T.copy()    

        for i in range(1, self.nx -1):
            k = self.p["pcm_thermal_conductivity_k"]
            rho = self.p["pcm_density"]
            cp_eff = self.effective_heat_capacity(self.T[i])
            alpha = k / (rho * cp_eff)

            T_new[i] = self.T[i] + alpha * (self.p["dt"] / self.dx ** 2) * (self.T[i+1] - 2*self.T[i] + self.T[i-1])
        
        # boundary conditions
        T_new[0] = self.p["inlet_temperature"]
        T_new[-1] = T_new[-2]

        #update
        self.T = T_new
    
    "-----------------------------------------------------------------------------"

    def compute_melt_fraction(self, T):
        """Compute melt fraction using enthalpy method."""

        Tm = self.p["pcm_melting_temperature"]
        melt_range = 2.0

        # enthalpy relative to reference
        # fully solid
        solid =  T <= (Tm - melt_range/2)

        # fully liquid
        liquid =  T >= (Tm + melt_range/2)

        # mushy (melting) region
        mushy = (~solid) & (~liquid)
        melt_fraction = np.zeros_like(T)
        melt_fraction[liquid] = 1.0
        melt_fraction[mushy] = (T[mushy] - (Tm - melt_range/2)) / melt_range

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

        return sensible + latent_part

    def run(self):
        """Run the full simulation."""

        time_steps = int(self.p["simulation_time"] / self.p['dt'])
        
        temperature_history = []
        melt_history = []
        energy_history = []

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
        
        output = {
            "temperature_curve" : np.array(temperature_history),
            "melt_fraction_curve" : np.array(melt_history),
            "stored_energy_curve" : np.array(energy_history)
        }

        return output
from tes_simulator import TES_Simulator

params = {
    "inlet_temperature" : 60,
    "mass_flow_rate" : 0.02,
    "initial_pcm_temperature" : 25,
    "pcm_density" : 900,
    "pcm_specific_heat_cp" : 2200,
    "pcm_thermal_conductivity_k" : 0.3,
    "pcm_latent_heat" : 150000,
    "pcm_melting_temperature" : 45,
    "tank_height" : 0.2,
    "tank_diameter" : 0.1,
    "fin_length" : 0.02,
    "number_of_fins" : 4,
    "simulation_time" : 2000,
    "dt" : 1.0
}

sim = TES_Simulator(params)
result = sim.run()

print("Simulation completed.")
print("Temperature curve shape : ", result["temperature_curve"].shape)
print("Melt fraction shape: ",result["melt_fraction_curve"].shape)
print("Stored energy shape: ",result["stored_energy_curve"].shape)
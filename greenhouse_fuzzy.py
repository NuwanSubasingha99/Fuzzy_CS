"""
Smart Greenhouse Adaptive Fuzzy Climate Control System
- Mamdani and Takagi-Sugeno fuzzy controllers
- Simple adaptation to plant growth stage
- Basic simulation with changing conditions

Requirements:
    pip install numpy matplotlib scikit-fuzzy
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time

# ────────────────────────────────────────────────────────────────
#  1. Define plant-specific ideal conditions (midpoints used)
# ────────────────────────────────────────────────────────────────

PLANTS = {
    "Tomatoes": {
        "Seedling":   (24.0, 90.0),
        "Vegetative": (24.0, 75.0),
        "Flowering":  (21.5, 65.0)
    },
    "Capsicum": {
        "Seedling":   (24.0, 90.0),
        "Vegetative": (24.5, 75.0),
        "Flowering":  (23.0, 65.0)
    },
    "Cucumbers": {
        "Seedling":   (24.5, 90.0),
        "Vegetative": (26.0, 77.5),
        "Flowering":  (24.0, 70.0)
    }
}

STAGES = ["Seedling", "Vegetative", "Flowering"]
STAGE_INDEX = {s: i for i, s in enumerate(STAGES)}

# ────────────────────────────────────────────────────────────────
#  2. Universe of discourse
# ────────────────────────────────────────────────────────────────

TEMP_ERROR_RANGE = np.arange(-12, 12.1, 0.2)      # °C
HUM_ERROR_RANGE  = np.arange(-35, 35.1, 0.5)      # %
CH_POWER_RANGE   = np.arange(-100, 100.1, 1.0)    # -100 = full cooling, +100 = full heating
MIST_RANGE       = np.arange(0, 100.1, 1.0)       # % misting intensity


# ────────────────────────────────────────────────────────────────
#  3. Define fuzzy sets (same for both controllers)
# ────────────────────────────────────────────────────────────────

def create_membership_functions():
    labels = ['very_low', 'low', 'zero', 'high', 'very_high']

    temp = ctrl.Antecedent(TEMP_ERROR_RANGE, 'temperature_error')
    hum  = ctrl.Antecedent(HUM_ERROR_RANGE,  'humidity_error')

    # Automatic triangular membership functions (5 sets)
    temp.automf(5, names=labels)
    hum.automf(5, names=labels)

    # Output for Mamdani
    ch_mamdani  = ctrl.Consequent(CH_POWER_RANGE,  'cool_heat_power')
    mist_mamdani = ctrl.Consequent(MIST_RANGE,     'misting_intensity')

    ch_mamdani.automf(5,   names=labels)
    mist_mamdani.automf(5, names=labels)

    return temp, hum, ch_mamdani, mist_mamdani


# ────────────────────────────────────────────────────────────────
#  4. Create Mamdani controller
# ────────────────────────────────────────────────────────────────

def create_mamdani_controller(temp, hum, ch, mist):
    rules = []

    # Some example patterns (25+ rules recommended - this is a starter set)
    # You should expand this list significantly for better performance

    # Temperature dominant cases
    rules.append(ctrl.Rule(temp['very_high'] & hum['very_low'],  (ch['very_high negative'], mist['very_high'])))
    rules.append(ctrl.Rule(temp['very_high'] & hum['low'],       (ch['high negative'],     mist['high'])))
    rules.append(ctrl.Rule(temp['very_high'],                    (ch['very_high negative'], mist['medium'])))
    rules.append(ctrl.Rule(temp['high'] & hum['very_low'],       (ch['high negative'],     mist['high'])))
    rules.append(ctrl.Rule(temp['high'],                         (ch['high negative'],     mist['medium'])))

    # Cold cases
    rules.append(ctrl.Rule(temp['very_low'] & hum['very_high'],  (ch['very_high positive'], mist['very_low'])))
    rules.append(ctrl.Rule(temp['very_low'] & hum['high'],       (ch['high positive'],     mist['low'])))
    rules.append(ctrl.Rule(temp['very_low'],                     (ch['very_high positive'], mist['very_low'])))

    # Comfort zone
    rules.append(ctrl.Rule(temp['zero'] & hum['zero'],           (ch['zero'], mist['low'])))
    rules.append(ctrl.Rule(temp['zero'] & hum['low'],            (ch['zero'], mist['medium'])))
    rules.append(ctrl.Rule(temp['zero'] & hum['high'],           (ch['zero'], mist['high'])))

    # More combinations (add ~15-20 more similar patterns)
    rules.append(ctrl.Rule(temp['high'] & hum['very_high'],      (ch['medium negative'], mist['very_high'])))
    rules.append(ctrl.Rule(temp['low'] & hum['very_low'],        (ch['medium positive'], mist['very_low'])))
    rules.append(ctrl.Rule(temp['very_high'] & hum['zero'],      (ch['very_high negative'], mist['medium'])))
    rules.append(ctrl.Rule(temp['very_low'] & hum['zero'],       (ch['very_high positive'], mist['low'])))
    rules.append(ctrl.Rule(temp['high'] & hum['zero'],           (ch['high negative'], mist['medium'])))

    # Add even more rules here to reach ≥25...

    control_system = ctrl.ControlSystem(rules)
    sim = ctrl.ControlSystemSimulation(control_system)

    return sim


# ────────────────────────────────────────────────────────────────
#  5. Create simple Takagi-Sugeno style controller (linear outputs)
# ────────────────────────────────────────────────────────────────

def create_sugeno_controller(temp, hum):
    # Sugeno → outputs are crisp linear functions

    ch_sugeno  = ctrl.Consequent(CH_POWER_RANGE,  'cool_heat_power',  kind='sugeno')
    mist_sugeno = ctrl.Consequent(MIST_RANGE,     'misting_intensity', kind='sugeno')

    # Define simple linear consequents (you can tune coefficients)
    # Format: output = a*temp_error + b*hum_error + c

    rules_sugeno = []

    # Very hot & dry → strong cooling + strong mist
    rules_sugeno.append(ctrl.Rule(temp['very_high'] & hum['very_low'],
                                  (ch_sugeno.output['very_high negative'],
                                   mist_sugeno.output['very_high'])))

    # Very hot → strong cooling
    rules_sugeno.append(ctrl.Rule(temp['very_high'],
                                  (ch_sugeno.output['very_high negative'],
                                   mist_sugeno.output['medium'])))

    # Very cold → strong heating, low mist
    rules_sugeno.append(ctrl.Rule(temp['very_low'],
                                  (ch_sugeno.output['very_high positive'],
                                   mist_sugeno.output['very_low'])))

    # Comfort zone
    rules_sugeno.append(ctrl.Rule(temp['zero'] & hum['zero'],
                                  (ch_sugeno.output['zero'],
                                   mist_sugeno.output['low'])))

    # Add many more rules...

    # For simplicity we reuse same membership functions but different consequents
    ctrl_sys_sugeno = ctrl.ControlSystem(rules_sugeno)
    sim_sugeno = ctrl.ControlSystemSimulation(ctrl_sys_sugeno)

    return sim_sugeno


# ────────────────────────────────────────────────────────────────
#  6. Simulation function with stage changes
# ────────────────────────────────────────────────────────────────

def run_simulation(plant_name="Tomatoes", duration=600, stage_changes=None):
    """
    stage_changes: list of tuples (time_step, new_stage)
    """
    if stage_changes is None:
        stage_changes = [(150, "Vegetative"), (350, "Flowering")]

    # Select plant
    plant_data = PLANTS[plant_name]

    # Controllers
    temp_ant, hum_ant, ch_mam, mist_mam = create_membership_functions()
    mam_sim = create_mamdani_controller(temp_ant, hum_ant, ch_mam, mist_mam)
    # sugeno_sim = create_sugeno_controller(temp_ant, hum_ant)   # uncomment when ready

    # History
    t_history = []
    temp_history = []
    hum_history = []
    ch_history = []
    mist_history = []
    stage_history = []

    current_stage = "Seedling"
    desired_temp, desired_hum = plant_data[current_stage]

    np.random.seed(42)

    for step in range(duration):
        # Stage change?
        for ts, new_stage in stage_changes:
            if step == ts:
                current_stage = new_stage
                desired_temp, desired_hum = plant_data[current_stage]
                print(f"Stage changed to {current_stage} at step {step}")

        # Simulate weather disturbance + plant reaction
        weather_noise_t = 5.0 * np.sin(step / 40) + np.random.normal(0, 2.5)
        weather_noise_h = 12.0 * np.cos(step / 55) + np.random.normal(0, 6)

        current_temp = desired_temp + weather_noise_t
        current_hum  = desired_hum  + weather_noise_h

        # Errors
        temp_err = current_temp - desired_temp
        hum_err  = current_hum  - desired_hum

        # Compute control action (Mamdani)
        mam_sim.input['temperature_error'] = temp_err
        mam_sim.input['humidity_error']    = hum_err
        mam_sim.compute()

        ch_action  = mam_sim.output['cool_heat_power']
        mist_action = mam_sim.output['misting_intensity']

        # Very simple plant dynamics simulation (low-pass filter)
        current_temp += 0.08 * ch_action - 0.03 * mist_action
        current_hum  -= 0.12 * mist_action + 0.01 * abs(ch_action)

        # Save data
        t_history.append(step)
        temp_history.append(current_temp)
        hum_history.append(current_hum)
        ch_history.append(ch_action)
        mist_history.append(mist_action)
        stage_history.append(current_stage)

    return {
        'time': np.array(t_history),
        'temp': np.array(temp_history),
        'hum':  np.array(hum_history),
        'ch':   np.array(ch_history),
        'mist': np.array(mist_history),
        'stage': stage_history,
        'desired_temp': desired_temp,
        'desired_hum': desired_hum
    }


# ────────────────────────────────────────────────────────────────
#  7. Plotting
# ────────────────────────────────────────────────────────────────

def plot_results(results, title="Greenhouse Control Simulation"):
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(3, 1, height_ratios=[3, 2, 1.5])

    ax1 = fig.add_subplot(gs[0])
    ax1.plot(results['time'], results['temp'], label='Temperature (°C)', color='darkred')
    ax1.axhline(results['desired_temp'], color='red', linestyle='--', alpha=0.6, label='Setpoint')
    ax1.set_ylabel('Temperature (°C)')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(results['time'], results['hum'], label='Humidity (%)', color='darkblue')
    ax2.axhline(results['desired_hum'], color='blue', linestyle='--', alpha=0.6)
    ax2.set_ylabel('Humidity (%)')
    ax2.legend(loc='upper right')

    ax3 = fig.add_subplot(gs[1], sharex=ax1)
    ax3.plot(results['time'], results['ch'], label='Cool/Heat power (%)', color='teal')
    ax3.axhline(0, color='gray', linestyle='-', alpha=0.5)
    ax3.set_ylabel('Heat / Cool (%)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(gs[2], sharex=ax1)
    ax4.plot(results['time'], results['mist'], label='Misting (%)', color='olive')
    ax4.set_ylabel('Misting (%)')
    ax4.set_xlabel('Time (steps)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # Stage background coloring
    stage_colors = {'Seedling':'#fff7bc', 'Vegetative':'#c7e9b4', 'Flowering':'#f7fcb9'}
    prev_stage = None
    start = 0
    for i, stage in enumerate(results['stage']):
        if stage != prev_stage and prev_stage is not None:
            ax1.axvspan(start, i, alpha=0.12, color=stage_colors.get(prev_stage, 'gray'))
            start = i
        prev_stage = stage
    # last segment
    ax1.axvspan(start, len(results['time']), alpha=0.12, color=stage_colors.get(prev_stage, 'gray'))

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


# ────────────────────────────────────────────────────────────────
#  Main execution
# ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running example simulation for Tomatoes...\n")

    results = run_simulation(
        plant_name="Tomatoes",
        duration=800,
        stage_changes=[(200, "Vegetative"), (450, "Flowering"), (650, "Seedling")]
    )

    plot_results(results, "Tomatoes - Adaptive Fuzzy Greenhouse Control (Mamdani)")

    print("\nSimulation finished.")
    print("Next steps to improve:")
    print("  1. Add many more rules (aim for 35–60)")
    print("  2. Implement Takagi-Sugeno version properly")
    print("  3. Add adaptation of membership functions")
    print("  4. Run multiple simulations → compute metrics")
    print("  5. Add optimization (scipy.optimize or DEAP)")
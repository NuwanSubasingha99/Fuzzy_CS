"""
Smart Greenhouse Adaptive Fuzzy Climate Control System (Mamdani) - Enhanced Version
- Stage-dependent control gains (simple adaptation)
- Performance metrics calculation
- Previous improvements: smoothing, reduced aggressiveness, more rules

Last updated: added adaptation + metrics
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ────────────────────────────────────────────────────────────────
# 1. Plant ideal conditions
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

# Stage-dependent gains (simple adaptation)
STAGE_GAINS = {
    "Seedling":   {"ch_gain": 1.25, "mist_gain": 1.20},   # more aggressive misting
    "Vegetative": {"ch_gain": 1.00, "mist_gain": 1.00},   # balanced
    "Flowering":  {"ch_gain": 0.85, "mist_gain": 1.35}    # more sensitive to humidity
}

# ────────────────────────────────────────────────────────────────
# 2. Universes
# ────────────────────────────────────────────────────────────────

TEMP_ERROR_UNIVERSE = np.arange(-15.0, 15.1, 0.2)
HUM_ERROR_UNIVERSE  = np.arange(-40.0, 40.1, 0.5)
COOL_HEAT_UNIVERSE  = np.arange(-100.0, 100.1, 1.0)
MIST_UNIVERSE       = np.arange(0.0, 100.1, 1.0)


# ────────────────────────────────────────────────────────────────
# 3. Fuzzy variables (same as before – reduced aggressiveness)
# ────────────────────────────────────────────────────────────────

def define_fuzzy_variables():
    temp_error = ctrl.Antecedent(TEMP_ERROR_UNIVERSE, 'temp_error')
    hum_error  = ctrl.Antecedent(HUM_ERROR_UNIVERSE,  'hum_error')

    temp_error['very_cold']   = fuzz.trimf(TEMP_ERROR_UNIVERSE, [-15, -15, -6])
    temp_error['cold']        = fuzz.trimf(TEMP_ERROR_UNIVERSE, [-9, -4, 0])
    temp_error['zero']        = fuzz.trimf(TEMP_ERROR_UNIVERSE, [-3.5, 0, 3.5])
    temp_error['hot']         = fuzz.trimf(TEMP_ERROR_UNIVERSE, [0, 4, 9])
    temp_error['very_hot']    = fuzz.trimf(TEMP_ERROR_UNIVERSE, [6, 15, 15])

    hum_error['very_dry']     = fuzz.trimf(HUM_ERROR_UNIVERSE, [-40, -40, -12])
    hum_error['dry']          = fuzz.trimf(HUM_ERROR_UNIVERSE, [-20, -8, 0])
    hum_error['neutral']      = fuzz.trimf(HUM_ERROR_UNIVERSE, [-6, 0, 6])
    hum_error['humid']        = fuzz.trimf(HUM_ERROR_UNIVERSE, [0, 8, 18])
    hum_error['very_humid']   = fuzz.trimf(HUM_ERROR_UNIVERSE, [12, 40, 40])

    cool_heat = ctrl.Consequent(COOL_HEAT_UNIVERSE, 'cool_heat_power')
    mist      = ctrl.Consequent(MIST_UNIVERSE, 'misting_intensity')

    cool_heat['strong_cooling'] = fuzz.trimf(COOL_HEAT_UNIVERSE, [-80, -80, -30])
    cool_heat['cooling']        = fuzz.trimf(COOL_HEAT_UNIVERSE, [-50, -20, 0])
    cool_heat['neutral']        = fuzz.trimf(COOL_HEAT_UNIVERSE, [-12, 0, 12])
    cool_heat['heating']        = fuzz.trimf(COOL_HEAT_UNIVERSE, [0, 20, 50])
    cool_heat['strong_heating'] = fuzz.trimf(COOL_HEAT_UNIVERSE, [30, 80, 80])

    mist['very_low']  = fuzz.trimf(MIST_UNIVERSE, [0, 0, 18])
    mist['low']       = fuzz.trimf(MIST_UNIVERSE, [10, 25, 40])
    mist['medium']    = fuzz.trimf(MIST_UNIVERSE, [30, 50, 65])
    mist['high']      = fuzz.trimf(MIST_UNIVERSE, [55, 70, 85])
    mist['very_high'] = fuzz.trimf(MIST_UNIVERSE, [75, 100, 100])

    return temp_error, hum_error, cool_heat, mist


# ────────────────────────────────────────────────────────────────
# 4. Rules (~45 rules)
# ────────────────────────────────────────────────────────────────

def create_mamdani_system():
    temp, hum, ch, mist = define_fuzzy_variables()

    rule_list = []

    # Very hot
    rule_list += [
        ctrl.Rule(temp['very_hot'] & hum['very_dry'],     (ch['strong_cooling'], mist['very_high'])),
        ctrl.Rule(temp['very_hot'] & hum['dry'],          (ch['strong_cooling'], mist['high'])),
        ctrl.Rule(temp['very_hot'] & hum['neutral'],      (ch['strong_cooling'], mist['medium'])),
        ctrl.Rule(temp['very_hot'] & hum['humid'],        (ch['cooling'],        mist['medium'])),
        ctrl.Rule(temp['very_hot'] & hum['very_humid'],   (ch['cooling'],        mist['high'])),
    ]

    # Hot
    rule_list += [
        ctrl.Rule(temp['hot'] & hum['very_dry'],          (ch['cooling'],        mist['very_high'])),
        ctrl.Rule(temp['hot'] & hum['dry'],               (ch['cooling'],        mist['high'])),
        ctrl.Rule(temp['hot'] & hum['neutral'],           (ch['cooling'],        mist['medium'])),
        ctrl.Rule(temp['hot'] & hum['humid'],             (ch['cooling'],        mist['medium'])),
        ctrl.Rule(temp['hot'] & hum['very_humid'],        (ch['neutral'],        mist['high'])),
    ]

    # Zero temp – emphasis on stability
    rule_list += [
        ctrl.Rule(temp['zero'] & hum['very_dry'],         (ch['neutral'],        mist['high'])),
        ctrl.Rule(temp['zero'] & hum['dry'],              (ch['neutral'],        mist['medium'])),
        ctrl.Rule(temp['zero'] & hum['neutral'],          (ch['neutral'],        mist['low'])),
        ctrl.Rule(temp['zero'] & hum['humid'],            (ch['neutral'],        mist['low'])),
        ctrl.Rule(temp['zero'] & hum['very_humid'],       (ch['neutral'],        mist['very_low'])),
        ctrl.Rule(temp['zero'] & hum['dry'],              (ch['neutral'],        mist['medium'])),
        ctrl.Rule(temp['zero'] & hum['humid'],            (ch['neutral'],        mist['low'])),
    ]

    # Cold
    rule_list += [
        ctrl.Rule(temp['cold'] & hum['very_dry'],         (ch['heating'],        mist['very_low'])),
        ctrl.Rule(temp['cold'] & hum['dry'],              (ch['heating'],        mist['low'])),
        ctrl.Rule(temp['cold'] & hum['neutral'],          (ch['heating'],        mist['low'])),
        ctrl.Rule(temp['cold'] & hum['humid'],            (ch['heating'],        mist['medium'])),
        ctrl.Rule(temp['cold'] & hum['very_humid'],       (ch['neutral'],        mist['medium'])),
    ]

    # Very cold
    rule_list += [
        ctrl.Rule(temp['very_cold'] & hum['very_dry'],    (ch['strong_heating'], mist['very_low'])),
        ctrl.Rule(temp['very_cold'] & hum['dry'],         (ch['strong_heating'], mist['very_low'])),
        ctrl.Rule(temp['very_cold'] & hum['neutral'],     (ch['strong_heating'], mist['low'])),
        ctrl.Rule(temp['very_cold'] & hum['humid'],       (ch['strong_heating'], mist['low'])),
        ctrl.Rule(temp['very_cold'] & hum['very_humid'],  (ch['heating'],         mist['medium'])),
    ]

    # Transitional
    rule_list += [
        ctrl.Rule(temp['hot'] & hum['very_humid'],        (ch['neutral'],        mist['very_high'])),
        ctrl.Rule(temp['cold'] & hum['very_dry'],         (ch['heating'],        mist['very_low'])),
        ctrl.Rule(temp['very_hot'] & hum['very_humid'],   (ch['cooling'],        mist['very_high'])),
        ctrl.Rule(temp['very_cold'] & hum['very_dry'],    (ch['strong_heating'], mist['very_low'])),
        ctrl.Rule(temp['hot'] & hum['humid'],             (ch['cooling'],        mist['high'])),
        ctrl.Rule(temp['cold'] & hum['dry'],              (ch['heating'],        mist['low'])),
    ]

    ctrl_system = ctrl.ControlSystem(rule_list)
    return ctrl.ControlSystemSimulation(ctrl_system), temp, hum, ch, mist


# ────────────────────────────────────────────────────────────────
# 5. Simulation with adaptation + metrics
# ────────────────────────────────────────────────────────────────

def run_greenhouse_simulation(plant="Tomatoes", total_steps=900,
                             stage_transitions=None):
    if stage_transitions is None:
        stage_transitions = {180: "Vegetative", 420: "Flowering", 680: "Seedling"}

    sim, _, _, _, _ = create_mamdani_system()

    plant_data = PLANTS[plant]
    current_stage = "Seedling"
    set_temp, set_hum = plant_data[current_stage]

    time_steps = []
    temps = []
    hums = []
    ch_powers = []
    mist_levels = []
    stages = []

    # np.random.seed(42)

    for step in range(total_steps):
        # Stage change + update setpoint + gains
        if step in stage_transitions:
            current_stage = stage_transitions[step]
            set_temp, set_hum = plant_data[current_stage]
            print(f"→ Stage changed to {current_stage} at step {step}")

        ch_gain   = STAGE_GAINS[current_stage]["ch_gain"]
        mist_gain = STAGE_GAINS[current_stage]["mist_gain"]

        # Disturbance
        weather_t = 4.0 * np.sin(step / 45.0) + np.random.normal(0, 2.0)
        weather_h = 10.0 * np.cos(step / 60.0) + np.random.normal(0, 5.0)

        current_temp = set_temp + weather_t
        current_hum  = set_hum  + weather_h

        temp_e = current_temp - set_temp
        hum_e  = current_hum  - set_hum

        sim.input['temp_error'] = temp_e
        sim.input['hum_error']  = hum_e
        sim.compute()

        ch_action   = sim.output['cool_heat_power']
        mist_action = sim.output['misting_intensity']

        # Apply stage-dependent gains
        ch_action   *= ch_gain
        mist_action *= mist_gain

        # EMA smoothing
        if step > 0:
            ch_action   = 0.3 * ch_action   + 0.7 * ch_powers[-1]
            mist_action = 0.3 * mist_action + 0.7 * mist_levels[-1]

        # Plant dynamics (reduced)
        current_temp += 0.03 * ch_action - 0.015 * mist_action
        current_hum  -= 0.06 * mist_action + 0.005 * abs(ch_action)

        # Record
        time_steps.append(step)
        temps.append(current_temp)
        hums.append(current_hum)
        ch_powers.append(ch_action)
        mist_levels.append(mist_action)
        stages.append(current_stage)

    # Convert to arrays
    temps_arr = np.array(temps)
    hums_arr  = np.array(hums)
    ch_arr    = np.array(ch_powers)
    mist_arr  = np.array(mist_levels)

    # Calculate desired setpoints per step for accurate error
    desired_temps = np.array([plant_data[s][0] for s in stages])
    desired_hums  = np.array([plant_data[s][1] for s in stages])

    # Performance metrics
    metrics = {
        "Avg |Temp Error| (°C)":    np.mean(np.abs(temps_arr - desired_temps)),
        "Avg |Humidity Error| (%)": np.mean(np.abs(hums_arr - desired_hums)),
        "Energy Usage (approx)":    np.sum(np.abs(ch_arr)) + 0.4 * np.sum(mist_arr),
        "Smoothness - Cool/Heat (std)":  np.std(ch_arr),
        "Smoothness - Misting (std)":    np.std(mist_arr),
        "Max Temp Deviation (°C)":  np.max(np.abs(temps_arr - desired_temps)),
        "Max Humidity Deviation (%)": np.max(np.abs(hums_arr - desired_hums))
    }

    print("\nPerformance Metrics:")
    for key, value in metrics.items():
        print(f"{key:30}: {value:.3f}")

    return {
        'time': np.array(time_steps),
        'temperature': temps_arr,
        'humidity': hums_arr,
        'cool_heat': ch_arr,
        'misting': mist_arr,
        'stage': stages,
        'setpoint_temp': desired_temps,   # now array per step
        'setpoint_hum': desired_hums
    }


# ────────────────────────────────────────────────────────────────
# 6. Plotting – updated to show per-step setpoint
# ────────────────────────────────────────────────────────────────

def plot_simulation(results, title="Greenhouse Fuzzy Control - Adaptive Mamdani"):
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(4, 1, height_ratios=[3, 2.5, 1.8, 1.2])

    ax1 = fig.add_subplot(gs[0])
    ax1.plot(results['time'], results['temperature'], 'darkred', label='Temperature (°C)')
    ax1.plot(results['time'], results['setpoint_temp'], 'r--', lw=1.5, alpha=0.8, label='Temp Setpoint')
    ax1.set_ylabel('Temperature (°C)')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(results['time'], results['humidity'], 'darkblue', label='Humidity (%)')
    ax2.plot(results['time'], results['setpoint_hum'], 'b--', lw=1.5, alpha=0.8, label='Hum Setpoint')
    ax2.set_ylabel('Humidity (%)')
    ax2.legend(loc='upper right')

    ax3 = fig.add_subplot(gs[1], sharex=ax1)
    ax3.plot(results['time'], results['cool_heat'], color='teal', label='Cool/Heat power (%)')
    ax3.axhline(0, color='gray', ls='-', alpha=0.5)
    ax3.set_ylabel('Cool ← → Heat (%)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(gs[2], sharex=ax1)
    ax4.plot(results['time'], results['misting'], color='olive', label='Misting intensity (%)')
    ax4.set_ylabel('Misting (%)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # Stage shading
    stage_colors = {'Seedling': '#fff7bc', 'Vegetative': '#c7e9b4', 'Flowering': '#f7fcb9'}
    prev = None
    start = 0
    for i, s in enumerate(results['stage']):
        if s != prev and prev is not None:
            ax1.axvspan(start, i, color=stage_colors.get(prev, 'gray'), alpha=0.12)
            start = i
        prev = s
    ax1.axvspan(start, len(results['time']), color=stage_colors.get(prev, 'gray'), alpha=0.12)

    ax5 = fig.add_subplot(gs[3], sharex=ax1)
    ax5.set_yticks([])
    ax5.set_xlabel('Time steps')
    ax5.text(0.02, 0.5, 'Stage background shading', transform=ax5.transAxes, va='center')

    fig.suptitle(title, fontsize=15, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


# ────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running multiple simulations for comparison...\n")
    
    num_runs = 5
    seeds = [42, 123, 777, 999, 555]
    
    all_metrics = []
    
    for i, seed in enumerate(seeds, 1):
        print(f"\nSimulation {i}/{num_runs} (seed={seed})")
        
        np.random.seed(seed)
        
        res = run_greenhouse_simulation(
            plant="Tomatoes",
            total_steps=900,
            stage_transitions={180: "Vegetative", 420: "Flowering", 680: "Seedling"}
        )
        
        # Assume you return metrics dict from the function or compute here
        # For now – print what you have
        # You should collect res['metrics'] or similar
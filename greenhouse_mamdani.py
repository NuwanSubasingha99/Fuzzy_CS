"""
Smart Greenhouse Adaptive Fuzzy Climate Control System (Mamdani) - Improved Version
- Added output smoothing (EMA)
- Reduced controller aggressiveness
- More balanced rules (especially near zero)
- Reduced plant dynamics gains

Last updated: smoother behavior, less oscillation
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ────────────────────────────────────────────────────────────────
# 1. Plant ideal conditions (midpoints used as setpoints)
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

# ────────────────────────────────────────────────────────────────
# 2. Universe of discourse
# ────────────────────────────────────────────────────────────────

TEMP_ERROR_UNIVERSE = np.arange(-15.0, 15.1, 0.2)     # °C error
HUM_ERROR_UNIVERSE  = np.arange(-40.0, 40.1, 0.5)     # % error
COOL_HEAT_UNIVERSE  = np.arange(-100.0, 100.1, 1.0)   # % : negative=cooling
MIST_UNIVERSE       = np.arange(0.0, 100.1, 1.0)      # % misting


# ────────────────────────────────────────────────────────────────
# 3. Membership functions – REDUCED AGGRESSIVENESS
# ────────────────────────────────────────────────────────────────

def define_fuzzy_variables():
    temp_error = ctrl.Antecedent(TEMP_ERROR_UNIVERSE, 'temp_error')
    hum_error  = ctrl.Antecedent(HUM_ERROR_UNIVERSE,  'hum_error')

    # Temperature error
    temp_error['very_cold']   = fuzz.trimf(TEMP_ERROR_UNIVERSE, [-15, -15, -6])
    temp_error['cold']        = fuzz.trimf(TEMP_ERROR_UNIVERSE, [-9, -4, 0])
    temp_error['zero']        = fuzz.trimf(TEMP_ERROR_UNIVERSE, [-3.5, 0, 3.5])
    temp_error['hot']         = fuzz.trimf(TEMP_ERROR_UNIVERSE, [0, 4, 9])
    temp_error['very_hot']    = fuzz.trimf(TEMP_ERROR_UNIVERSE, [6, 15, 15])

    # Humidity error
    hum_error['very_dry']     = fuzz.trimf(HUM_ERROR_UNIVERSE, [-40, -40, -12])
    hum_error['dry']          = fuzz.trimf(HUM_ERROR_UNIVERSE, [-20, -8, 0])
    hum_error['neutral']      = fuzz.trimf(HUM_ERROR_UNIVERSE, [-6, 0, 6])
    hum_error['humid']        = fuzz.trimf(HUM_ERROR_UNIVERSE, [0, 8, 18])
    hum_error['very_humid']   = fuzz.trimf(HUM_ERROR_UNIVERSE, [12, 40, 40])

    # Outputs
    cool_heat = ctrl.Consequent(COOL_HEAT_UNIVERSE, 'cool_heat_power')
    mist      = ctrl.Consequent(MIST_UNIVERSE, 'misting_intensity')

    # Reduced aggressiveness – smaller max values and narrower strong actions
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
# 4. Fuzzy rules – MORE BALANCED + more near-zero rules (~45)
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

    # Zero temp – more rules for stability
    rule_list += [
        ctrl.Rule(temp['zero'] & hum['very_dry'],         (ch['neutral'],        mist['high'])),
        ctrl.Rule(temp['zero'] & hum['dry'],              (ch['neutral'],        mist['medium'])),
        ctrl.Rule(temp['zero'] & hum['neutral'],          (ch['neutral'],        mist['low'])),
        ctrl.Rule(temp['zero'] & hum['humid'],            (ch['neutral'],        mist['low'])),
        ctrl.Rule(temp['zero'] & hum['very_humid'],       (ch['neutral'],        mist['very_low'])),
        ctrl.Rule(temp['zero'] & hum['dry'] & temp['zero'], (ch['neutral'],     mist['medium'])),   # extra emphasis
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

    # Mixed / transitional rules (helps smoothness)
    rule_list += [
        ctrl.Rule(temp['hot'] & hum['very_humid'],        (ch['neutral'],        mist['very_high'])),
        ctrl.Rule(temp['cold'] & hum['very_dry'],         (ch['heating'],        mist['very_low'])),
        ctrl.Rule(temp['very_hot'] & hum['very_humid'],   (ch['cooling'],        mist['very_high'])),
        ctrl.Rule(temp['very_cold'] & hum['very_dry'],    (ch['strong_heating'], mist['very_low'])),
        ctrl.Rule(temp['hot'] & hum['humid'],             (ch['cooling'],        mist['high'])),
        ctrl.Rule(temp['cold'] & hum['dry'],              (ch['heating'],        mist['low'])),
        ctrl.Rule(temp['zero'] & hum['very_dry'],         (ch['neutral'],        mist['high'])),
        ctrl.Rule(temp['zero'] & hum['very_humid'],       (ch['neutral'],        mist['very_low'])),
    ]

    ctrl_system = ctrl.ControlSystem(rule_list)
    simulation = ctrl.ControlSystemSimulation(ctrl_system)

    return simulation, temp, hum, ch, mist


# ────────────────────────────────────────────────────────────────
# 5. Simulation with smoothing + reduced dynamics
# ────────────────────────────────────────────────────────────────

def run_greenhouse_simulation(plant="Tomatoes", total_steps=900,
                             stage_transitions=None):
    if stage_transitions is None:
        stage_transitions = {180: "Vegetative", 420: "Flowering", 680: "Seedling"}

    sim, temp_var, hum_var, ch_var, mist_var = create_mamdani_system()

    plant_data = PLANTS[plant]
    current_stage = "Seedling"
    set_temp, set_hum = plant_data[current_stage]

    time_steps = []
    temps = []
    hums = []
    ch_powers = []
    mist_levels = []
    stages = []

    np.random.seed(42)

    for step in range(total_steps):
        # Stage change
        if step in stage_transitions:
            current_stage = stage_transitions[step]
            set_temp, set_hum = plant_data[current_stage]
            print(f"→ Stage changed to {current_stage} at step {step}")

        # Disturbance
        weather_t = 4.0 * np.sin(step / 45.0) + np.random.normal(0, 2.0)
        weather_h = 10.0 * np.cos(step / 60.0) + np.random.normal(0, 5.0)

        current_temp = set_temp + weather_t
        current_hum  = set_hum  + weather_h

        temp_e = current_temp - set_temp
        hum_e  = current_hum  - set_hum

        # Fuzzy inference
        sim.input['temp_error'] = temp_e
        sim.input['hum_error']  = hum_e
        sim.compute()

        ch_action = sim.output['cool_heat_power']
        mist_action = sim.output['misting_intensity']

        # === EMA SMOOTHING (α = 0.3) ===
        if step > 0:
            ch_action   = 0.3 * ch_action   + 0.7 * ch_powers[-1]
            mist_action = 0.3 * mist_action + 0.7 * mist_levels[-1]

        # Reduced plant dynamics (less aggressive response)
        current_temp += 0.03 * ch_action - 0.015 * mist_action
        current_hum  -= 0.06 * mist_action + 0.005 * abs(ch_action)

        # Record
        time_steps.append(step)
        temps.append(current_temp)
        hums.append(current_hum)
        ch_powers.append(ch_action)
        mist_levels.append(mist_action)
        stages.append(current_stage)

    return {
        'time': np.array(time_steps),
        'temperature': np.array(temps),
        'humidity': np.array(hums),
        'cool_heat': np.array(ch_powers),
        'misting': np.array(mist_levels),
        'stage': stages,
        'setpoint_temp': set_temp,
        'setpoint_hum': set_hum
    }


# ────────────────────────────────────────────────────────────────
# 6. Plotting
# ────────────────────────────────────────────────────────────────

def plot_simulation(results, title="Greenhouse Fuzzy Control - Improved Mamdani"):
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(4, 1, height_ratios=[3, 2.5, 1.8, 1.2])

    ax1 = fig.add_subplot(gs[0])
    ax1.plot(results['time'], results['temperature'], 'darkred', label='Temperature (°C)')
    ax1.axhline(results['setpoint_temp'], color='red', ls='--', lw=1.2, alpha=0.7, label='Setpoint')
    ax1.set_ylabel('Temperature (°C)')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(results['time'], results['humidity'], 'darkblue', label='Humidity (%)')
    ax2.axhline(results['setpoint_hum'], color='blue', ls='--', lw=1.2, alpha=0.7)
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
    print("Starting improved greenhouse fuzzy control simulation...\n")

    sim_results = run_greenhouse_simulation(
        plant="Tomatoes",
        total_steps=900,
        stage_transitions={180: "Vegetative", 420: "Flowering", 680: "Seedling"}
    )

    plot_simulation(sim_results, "Tomatoes - Improved Mamdani Fuzzy Control (smoother)")

    print("\nSimulation completed.")
    print("Changes applied:")
    print("  • EMA smoothing on control outputs (α=0.3)")
    print("  • Reduced max cooling/heating strength")
    print("  • More balanced rules near zero error")
    print("  • Less aggressive plant dynamics")
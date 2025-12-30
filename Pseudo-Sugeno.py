"""
Smart Greenhouse Adaptive Fuzzy Climate Control System
Pseudo-Takagi-Sugeno version (manual weighted-average linear consequents)
FIXED: KeyError by adding missing 'medium_high_mist' label
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import interp_membership
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ────────────────────────────────────────────────────────────────
# 1. Constants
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

STAGE_GAINS = {
    "Seedling":   {"ch_gain": 1.25, "mist_gain": 1.20},
    "Vegetative": {"ch_gain": 1.00, "mist_gain": 1.00},
    "Flowering":  {"ch_gain": 0.85, "mist_gain": 1.35}
}

TEMP_ERROR_UNIVERSE = np.arange(-15.0, 15.1, 0.2)
HUM_ERROR_UNIVERSE  = np.arange(-40.0, 40.1, 0.5)
COOL_HEAT_UNIVERSE  = np.arange(-100.0, 100.1, 1.0)
MIST_UNIVERSE       = np.arange(0.0, 100.1, 1.0)


# ────────────────────────────────────────────────────────────────
# 2. Membership functions (arrays)
# ────────────────────────────────────────────────────────────────

def define_fuzzy_variables():
    temp_mf = {}
    hum_mf  = {}

    temp_mf['very_cold']   = fuzz.trimf(TEMP_ERROR_UNIVERSE, [-15, -15, -6])
    temp_mf['cold']        = fuzz.trimf(TEMP_ERROR_UNIVERSE, [-9, -4, 0])
    temp_mf['zero']        = fuzz.trimf(TEMP_ERROR_UNIVERSE, [-3.5, 0, 3.5])
    temp_mf['hot']         = fuzz.trimf(TEMP_ERROR_UNIVERSE, [0, 4, 9])
    temp_mf['very_hot']    = fuzz.trimf(TEMP_ERROR_UNIVERSE, [6, 15, 15])

    hum_mf['very_dry']     = fuzz.trimf(HUM_ERROR_UNIVERSE, [-40, -40, -12])
    hum_mf['dry']          = fuzz.trimf(HUM_ERROR_UNIVERSE, [-20, -8, 0])
    hum_mf['neutral']      = fuzz.trimf(HUM_ERROR_UNIVERSE, [-6, 0, 6])
    hum_mf['humid']        = fuzz.trimf(HUM_ERROR_UNIVERSE, [0, 8, 18])
    hum_mf['very_humid']   = fuzz.trimf(HUM_ERROR_UNIVERSE, [12, 40, 40])

    return temp_mf, hum_mf


# ────────────────────────────────────────────────────────────────
# 3. Pseudo-Sugeno computation
# ────────────────────────────────────────────────────────────────

def compute_pseudo_sugeno(temp_e, hum_e):
    temp_mf, hum_mf = define_fuzzy_variables()

    # Evaluate membership degrees at current input values
    temp_deg = {
        'very_cold': interp_membership(TEMP_ERROR_UNIVERSE, temp_mf['very_cold'], temp_e),
        'cold':      interp_membership(TEMP_ERROR_UNIVERSE, temp_mf['cold'], temp_e),
        'zero':      interp_membership(TEMP_ERROR_UNIVERSE, temp_mf['zero'], temp_e),
        'hot':       interp_membership(TEMP_ERROR_UNIVERSE, temp_mf['hot'], temp_e),
        'very_hot':  interp_membership(TEMP_ERROR_UNIVERSE, temp_mf['very_hot'], temp_e)
    }

    hum_deg = {
        'very_dry':   interp_membership(HUM_ERROR_UNIVERSE, hum_mf['very_dry'], hum_e),
        'dry':        interp_membership(HUM_ERROR_UNIVERSE, hum_mf['dry'], hum_e),
        'neutral':    interp_membership(HUM_ERROR_UNIVERSE, hum_mf['neutral'], hum_e),
        'humid':      interp_membership(HUM_ERROR_UNIVERSE, hum_mf['humid'], hum_e),
        'very_humid': interp_membership(HUM_ERROR_UNIVERSE, hum_mf['very_humid'], hum_e)
    }

    # Linear consequents [a * temp_e + b * hum_e + c]
    consequents_ch = {
        'very_hot_dry':  [-18.0, -0.8, -12.0],
        'very_hot':      [-15.0, -0.4, -6.0],
        'hot':           [-10.0, -0.3,  0.0],
        'zero':          [  0.0,  0.0,  0.0],
        'cold':          [  8.0,  0.2,  5.0],
        'very_cold':     [ 14.0,  0.6, 12.0]
    }

    consequents_mist = {
        'very_high_mist':   [0.0, 1.8, 75.0],
        'medium_high_mist': [0.0, 1.5, 65.0],     # ← added missing label
        'high_mist':        [0.0, 1.4, 65.0],
        'medium_mist':      [0.0, 0.9, 45.0],
        'low_mist':         [0.0, 0.4, 25.0],
        'very_low_mist':    [0.0, 0.1, 10.0]
    }

    rules = [
        (temp_deg['very_hot'] * hum_deg['very_dry'], 'very_hot_dry', 'very_high_mist'),
        (temp_deg['very_hot'],                       'very_hot',     'medium_high_mist'), 
        (temp_deg['hot'] * hum_deg['very_dry'],      'hot',          'very_high_mist'),
        (temp_deg['hot'],                            'hot',          'medium_mist'),
        (temp_deg['zero'] * hum_deg['neutral'],      'zero',         'low_mist'),
        (temp_deg['zero'] * hum_deg['dry'],          'zero',         'medium_mist'),
        (temp_deg['zero'] * hum_deg['humid'],        'zero',         'medium_mist'),
        (temp_deg['zero'] * hum_deg['very_humid'],   'zero',         'high_mist'),
        (temp_deg['cold'],                           'cold',         'low_mist'),
        (temp_deg['very_cold'],                      'very_cold',    'very_low_mist'),
        # Extra transitional rules
        (temp_deg['very_hot'] * hum_deg['humid'],    'hot',          'high_mist'),
        (temp_deg['cold'] * hum_deg['very_dry'],     'cold',         'very_low_mist'),
    ]

    ch_numerator   = 0.0
    mist_numerator = 0.0
    denominator    = 0.0

    for firing, ch_label, mist_label in rules:
        weight = firing
        if weight > 0:
            a_ch, b_ch, c_ch = consequents_ch[ch_label]
            ch_value = a_ch * temp_e + b_ch * hum_e + c_ch

            a_mist, b_mist, c_mist = consequents_mist[mist_label]
            mist_value = a_mist * temp_e + b_mist * hum_e + c_mist

            ch_numerator   += weight * ch_value
            mist_numerator += weight * mist_value
            denominator    += weight

    if denominator <= 1e-6:
        ch_out   = 0.0
        mist_out = 30.0  # fallback
    else:
        ch_out   = ch_numerator / denominator
        mist_out = mist_numerator / denominator

    return ch_out, mist_out


# ────────────────────────────────────────────────────────────────
# 4. Simulation
# ────────────────────────────────────────────────────────────────

def run_pseudo_sugeno_simulation(plant="Tomatoes", total_steps=900,
                                 stage_transitions=None):
    if stage_transitions is None:
        stage_transitions = {180: "Vegetative", 420: "Flowering", 680: "Seedling"}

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
        if step in stage_transitions:
            current_stage = stage_transitions[step]
            set_temp, set_hum = plant_data[current_stage]
            print(f"→ Stage changed to {current_stage} at step {step}")

        ch_gain   = STAGE_GAINS[current_stage]["ch_gain"]
        mist_gain = STAGE_GAINS[current_stage]["mist_gain"]

        weather_t = 4.0 * np.sin(step / 45.0) + np.random.normal(0, 2.0)
        weather_h = 10.0 * np.cos(step / 60.0) + np.random.normal(0, 5.0)

        current_temp = set_temp + weather_t
        current_hum  = set_hum + weather_h

        temp_e = current_temp - set_temp
        hum_e  = current_hum - set_hum

        ch_action, mist_action = compute_pseudo_sugeno(temp_e, hum_e)

        ch_action   *= ch_gain
        mist_action *= mist_gain

        if step > 0:
            ch_action   = 0.3 * ch_action   + 0.7 * ch_powers[-1]
            mist_action = 0.3 * mist_action + 0.7 * mist_levels[-1]

        current_temp += 0.03 * ch_action - 0.015 * mist_action
        current_hum  -= 0.06 * mist_action + 0.005 * abs(ch_action)

        time_steps.append(step)
        temps.append(current_temp)
        hums.append(current_hum)
        ch_powers.append(ch_action)
        mist_levels.append(mist_action)
        stages.append(current_stage)

    temps_arr = np.array(temps)
    hums_arr  = np.array(hums)
    desired_temps = np.array([plant_data[s][0] for s in stages])
    desired_hums  = np.array([plant_data[s][1] for s in stages])

    metrics = {
        "Avg |Temp Error| (°C)":    np.mean(np.abs(temps_arr - desired_temps)),
        "Avg |Humidity Error| (%)": np.mean(np.abs(hums_arr - desired_hums)),
        "Energy Usage (approx)":    np.sum(np.abs(np.array(ch_powers))) + 0.4 * np.sum(np.array(mist_levels)),
        "Smoothness - Cool/Heat (std)":  np.std(ch_powers),
        "Smoothness - Misting (std)":    np.std(mist_levels),
        "Max Temp Deviation (°C)":  np.max(np.abs(temps_arr - desired_temps)),
        "Max Humidity Deviation (%)": np.max(np.abs(hums_arr - desired_hums))
    }

    print("\nPseudo-Takagi-Sugeno Performance Metrics:")
    for key, value in metrics.items():
        print(f"{key:30}: {value:.3f}")

    return {
        'time': np.array(time_steps),
        'temperature': temps_arr,
        'humidity': hums_arr,
        'cool_heat': np.array(ch_powers),
        'misting': np.array(mist_levels),
        'stage': stages,
        'setpoint_temp': desired_temps,
        'setpoint_hum': desired_hums,
        'metrics': metrics
    }


# ────────────────────────────────────────────────────────────────
# Plotting (same as your original)
# ────────────────────────────────────────────────────────────────

def plot_simulation(results, title="Greenhouse Fuzzy Control - Pseudo-Takagi-Sugeno"):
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


if __name__ == "__main__":
    print("Running pseudo-Takagi-Sugeno simulation...\n")
    results_ps = run_pseudo_sugeno_simulation(
        plant="Tomatoes",
        total_steps=900,
        stage_transitions={180: "Vegetative", 420: "Flowering", 680: "Seedling"}
    )
    plot_simulation(results_ps, "Tomatoes - Pseudo-Takagi-Sugeno Adaptive Fuzzy Control")
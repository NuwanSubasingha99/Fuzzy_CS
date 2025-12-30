# Fuzzy Greenhouse Simulation

Steps to create a Conda environment and run the pseudo-Takagi-Sugeno controller on Windows.

## 1) Create and activate the environment
```bash
conda create -n fuzzy-env python=3.11 -y
conda activate fuzzy-env
```

## 2) Install dependencies
```bash
conda install numpy matplotlib -y
pip install scikit-fuzzy
```

## 3) Run the simulation
From the project root (the folder containing `Pseudo-Sugeno.py`):
```bash
python Pseudo-Sugeno.py
```

## 4) Notes
- The script plots temperature, humidity, cool/heat power, and misting over simulated time.
- Default plant: Tomatoes; stage transitions occur at steps 180, 420, and 680.
- If you modify the script, rerun step 3 to see changes.

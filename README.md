# ACO-WarehouseBot

**Ant Colony Optimization for Autonomous Warehouse Order-Picking Route Planning**

Course Project for **6145 · Applied Artificial Intelligence** (City University of Hong Kong)  
Author: **Li Xintong (李昕彤)**

---

## Quick Links

- **5-Minute Demo Video (YouTube):** [Watch on YouTube](https://youtu.be/n3pywPakPuQ?si=53xme8FdmWHMF8up)
- **Live Interactive Demo (GitHub Pages):** [Open demo.html](https://liii-beef.github.io/ACO-WarehouseBot/demo.html)
- **Source Code & Repository (GitHub):** [liii-beef/ACO-WarehouseBot](https://github.com/liii-beef/ACO-WarehouseBot)
- **Project Report (PPTX):** [ACO_WarehouseBot_CityUHK.pptx](https://github.com/liii-beef/ACO-WarehouseBot/blob/main/ACO_WarehouseBot_CityUHK.pptx)

---

## Overview

Order picking accounts for roughly **55%** of total warehouse operating costs. In robotized fulfilment centres, Autonomous Guided Vehicles (AGVs) must visit scattered shelf locations and return to a packing depot along orthogonal aisles—an NP-hard Travelling Salesman Problem (TSP) where greedy rules waste travel time as order size grows.

**ACO-WarehouseBot** transfers the Ant Colony Optimization (ACO / Swarm Intelligence) framework from **Tutorial 5** onto a 42-shelf Manhattan aisle warehouse, augments it with **2-opt local refinement**, and benchmarks it across 10 random seeds against **Simulated Annealing (Tutorial 3)**, **Genetic Algorithm (Tutorial 4)**, and greedy heuristics.

![Warehouse Layout and Route](figures/warehouse_layout.png)

---

## Key Results

All stochastic methods are evaluated over **10 seeds** under a **2,000 candidate-tour budget** (`ACO + 2-opt` also reports its local-search reversal count and wall-clock runtime in `results.json`).

| Method | Small (10 picks) | Medium (20 picks) | Large (30 picks) | Large Runtime (s) |
| :--- | :---: | :---: | :---: | :---: |
| Random | 408.6 ± 40.9 m | 760.8 ± 44.1 m | 1142.2 ± 73.1 m | < 0.001 |
| Nearest Neighbor (NN) | 286.0 ± 0.0 m | 366.0 ± 0.0 m | 408.0 ± 0.0 m | < 0.001 |
| NN + 2-opt | 250.0 ± 0.0 m | 278.0 ± 0.0 m | 332.0 ± 0.0 m | < 0.001 |
| Simulated Annealing (Tutorial 3) | 235.2 ± 6.7 m | 281.6 ± 5.8 m | 326.6 ± 8.3 m | 0.016 |
| Genetic Algorithm (Tutorial 4) | 255.6 ± 14.9 m | 363.4 ± 46.0 m | 559.8 ± 39.4 m | 0.024 |
| Plain ACO (Tutorial 5) | 238.4 ± 5.8 m | 288.0 ± 8.6 m | 341.2 ± 9.2 m | 0.436 |
| **ACO + 2-opt (Proposed)** | **230.0 ± 0.0 m** | **278.0 ± 0.0 m** | **319.0 ± 1.1 m** | **1.034** |

### Highlights
- **Shortest & Most Stable Routes:** `ACO + 2-opt` achieves the shortest (or tied-shortest) closed-loop aisle tour at all three scales with near-zero variance across seeds (`SD = 0–1.1 m`).
- **Parameter Tuning Insight:** Retuning Tutorial 5 defaults (`α = 1.0, β = 5.0, ρ = 0.5`) to lower pheromone weight (`α = 0.5`), weaker greedy distance bias (`β = 1–3`), and slower evaporation (`ρ = 0.2`) reduces plain ACO's medium-order mean from **288.0 m** down to **278.0 m**.
- **Operational Impact (30-pick scenario vs. Nearest Neighbor):** Cuts travel distance by **~21.8%**, saving **2,472 AGV travel hours/year**, adding **+5 orders per 8-hour shift**, and reducing illustrative annual operating cost by **10.6%** (assumptions: `1.2 m/s` AGV, `12 s/pick`, `400 orders/day`, `300 days/year`).

---

## Repository Structure

```text
ACO-WarehouseBot/
├── aco_core.py                   # Warehouse model, ACO, 2-opt, SA, GA, and impact model
├── run_experiments.py            # Benchmark, sensitivity sweeps, and figure generator
├── demo.html                     # Interactive browser demo (standalone, no server needed)
├── results.json                  # Full reproducible experiment outputs
├── links.json                    # Metadata and deliverable links
├── ACO_WarehouseBot_CityUHK.pptx # 14-slide final project report
└── figures/                      # Generated benchmark, convergence, sensitivity & layout plots
```

---

## Quick Start

### 1. Run the Interactive Browser Demo
Open `demo.html` directly in any modern browser—or visit the [GitHub Pages Demo](https://liii-beef.github.io/ACO-WarehouseBot/demo.html)—to adjust `α`, `β`, `ρ`, colony size, order scale, and 2-opt refinement in real time.

### 2. Reproduce Experiments & Figures Locally
Requires Python 3.9+, `numpy`, `matplotlib`, and `pillow`:

```bash
pip install numpy matplotlib pillow
python3 run_experiments.py
```

This regenerates `results.json` and all plots inside `figures/`.

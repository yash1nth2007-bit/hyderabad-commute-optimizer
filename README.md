# Smart Metro & Last-Mile Commute Optimizer (Hyderabad Context)

**Course:** B.Tech CSE — Fundamentals of Artificial Intelligence (FAI)  
**Group:** Learning Group 05 (LG-05, 5 Members)  
**Repository:** https://github.com/yash1nth2007-bit/hyderabad-commute-optimizer  
**Demo Type:** 100% Offline, Local Interactive Streamlit Web App (No paid/external APIs)

---

## 1. Project Overview

Commuting across Hyderabad often requires combining **Hyderabad Metro (Blue, Red, and Green lines)** with **last-mile TSRTC buses or open auto-rickshaws**. Sudden monsoon rains, peak-hour traffic, transfer effort, and tight budgets make manual route picking hard.

This project models Hyderabad's transit network as an **intelligent multi-modal AI agent** featuring:
- **100% Offline Interactive Hyderabad Transit Map (SVG)** with animated active route & hover tooltips
- **4 One-Click Demo Presets** (`Normal Off-Peak`, `Heavy Rain Safety`, `Rain + Economy + Senior`, `Metro vs Bus`)
- **Uninformed Search (UCS)** vs **Informed Search (A\*)** comparison table & bar charts
- **CSP Constraint Checks & Backtracking Fallback** (budget, max transfers, Heavy Rain auto block, accessibility)
- **Multi-Pass Forward Chaining Advisories** (`R1`–`R8`)
- **State Space Action Plan** with preconditions and effects
- **Live Weather What-If Simulator** (`Clear` vs `Rain` vs `Heavy_Rain`)
- **Delay Risk Estimation** via **Bayesian Network CPT** + **Decision Tree Classifier**

---

## 2. Team Workload Split (LG-05)

| Member | Name & Roll No | Role | Assigned Files |
| :--- | :--- | :--- | :--- |
| **Member 1** | `[Member 1 Name - Roll No]` | Docs, Agent Formulation & Repo Setup | `src/__init__.py`, `requirements.txt`, `README.md` |
| **Member 2** | `[Member 2 Name - Roll No]` | Search & CSP Core Engineer | `src/search_and_csp.py` |
| **Member 3** | `[Member 3 Name - Roll No]` | Knowledge Base, Rules & Planner | `data/stations_kb.json`, `src/rules_and_planner.py` |
| **Member 4** | `[Member 4 Name - Roll No]` | Uncertainty, ML & Interactive UI | `data/commute_history.csv`, `src/uncertainty_ml.py`, `app.py` |
| **Member 5** | `[Member 5 Name - Roll No]` | Testing, Validation & Ethics Review | `test_cases.md`, `docs/screenshots/` |

---

## 3. Folder Structure

```text
hyderabad-commute-optimizer/
├── data/
│   ├── stations_kb.json          # 14 Hyderabad hubs (frames/slots) + 36 multi-modal edges
│   └── commute_history.csv       # 50 realistic commute samples for Decision Tree ML
├── docs/
│   └── screenshots/              # Live demo screenshots (Member 5)
├── src/
│   ├── __init__.py
│   ├── search_and_csp.py         # Member 2: UCS, A* Search, CSP Checker & Backtracking
│   ├── rules_and_planner.py      # Member 3: KB Loader, Forward Chaining, State Space Plan
│   └── uncertainty_ml.py         # Member 4: Bayesian Network (CPT), Decision Tree Classifier
├── app.py                        # Member 4: Interactive 5-tab Streamlit Live Demo UI
├── requirements.txt              # streamlit, pandas, scikit-learn
├── README.md                     # Member 1: PEAS, AI Ethics, Module I-IX, Setup
└── test_cases.md                 # Member 5: 10 verified test cases (10/10 PASS)
```

---

## 4. Intelligent Agent Formulation (PEAS)

**Agent Goal:** Recommend the fastest, safest, budget-compliant, and accessible multi-modal route across Hyderabad while clearly explaining every advisory, constraint check, and delay-risk prediction.

**Agent Type:** Hybrid **Goal-Based + Utility-Based + Learning Agent** operating in a partially observable, stochastic, sequential, dynamic, discrete transit graph.

| PEAS Component | Project Definition |
| :--- | :--- |
| **Performance Measure (P)** | Minimize weather/peak-adjusted travel time, stay within budget (₹), minimize transfers, enforce rain safety (no open auto in `Heavy_Rain`), maximize accessibility score, and reduce delay risk %. |
| **Environment (E)** | Hyderabad multi-modal transit graph: 14 hubs (Blue/Red/Green Metro + TSRTC Bus + Auto links), varying weather (`Clear`, `Rain`, `Heavy_Rain`), and peak-hour road congestion. |
| **Actuators (A)** | Interactive SVG map highlight, route timeline pills, step-by-step action plan, travel advisories, PASS/FAIL constraint checks, comparison charts, and delay-risk outputs. |
| **Sensors (S)** | Sidebar inputs (source, destination, weather, peak-hour toggle, max budget, max transfers, accessibility toggle), JSON knowledge base, and historical CSV dataset. |

---

## 5. AI Ethics Considerations

1. **Fare Fairness:** Students and budget-conscious commuters should not be pushed toward expensive auto-rickshaws when affordable public transit exists. When the user sets a budget below ₹60, Economy Mode (`R3`) automatically prioritizes affordable Metro and TSRTC Bus fares.
2. **Accessibility & Inclusion:** Senior citizens and commuters with mobility needs struggle with frequent transfers and open autos. Enabling Accessibility / Senior Mode (`R4` & `C4`) minimizes transfers, favors lift-equipped Metro hubs, and avoids open auto boarding.
3. **Rain & Commuter Safety:** Open auto-rickshaws expose commuters to waterlogging and traffic hazards during heavy Hyderabad rains. During `Heavy_Rain`, safety constraint `C3` strictly blocks open auto last-mile links and routes commuters via safer Metro or TSRTC Bus alternatives.
4. **Transparency & Explainability:** Every recommendation shows the exact triggered advisories, PASS/FAIL constraint checks, delay risk percentage, and model accuracy—avoiding "black-box" decisions.
5. **Offline Privacy:** The system runs 100% locally with no external APIs, accounts, or live GPS location tracking, protecting user privacy.

---

## 6. FAI Syllabus Mapping (Modules I–IX)

| Module | Topic | Implementation in Project | File(s) |
| :--- | :--- | :--- | :--- |
| **Module I** | Introduction & Intelligent Agent | PEAS table, agent goal, hybrid agent type, AI ethics | `README.md`, `app.py` (About tab) |
| **Module II** | Uninformed Search | **Uniform Cost Search (UCS)** minimizing total distance (`km`) with no heuristic (baseline) | `src/search_and_csp.py` |
| **Module III** | Informed Search | **A\* Search** minimizing weather/peak-adjusted time using admissible Haversine heuristic `h(n) = d(n, goal) / 0.85` | `src/search_and_csp.py` |
| **Module IV** | Constraint Satisfaction Problem (CSP) | Checks max budget (`₹`), max transfers, Heavy Rain no-auto, & accessibility; runs **Backtracking Fallback** on failure | `src/search_and_csp.py` |
| **Module V** | Inferences | **Forward Chaining Rule Engine** (`R1`–`R8`) with multi-pass chained inference (`R6`, `R7`) | `src/rules_and_planner.py` |
| **Module VI** | Knowledge Representation & Reasoning | 14 Hyderabad hubs represented as structured JSON **frames & slots** (lines, zone, accessibility, risk, coordinates) | `data/stations_kb.json`, `src/rules_and_planner.py` |
| **Module VII** | State Space Planning | Step-by-step plan (`Start` → `Advisory Check` → `Transit/Transfer/Last-Mile` → `Arrival & Feedback`) with **preconditions & effects** | `src/rules_and_planner.py` |
| **Module VIII** | Uncertainty in AI | **Bayesian Network CPT** computing `P(Delay \| Weather, Peak_Hour, Mode)` + transfer penalty | `src/uncertainty_ml.py` |
| **Module IX** | General Model of Learning Agents | scikit-learn **Decision Tree Classifier** trained on `data/commute_history.csv` predicting `Low`/`Medium`/`High` delay | `src/uncertainty_ml.py`, `data/commute_history.csv` |

---

## 7. Hyderabad Hubs Covered (14 Stations / Hubs)

- **Blue Line (Metro):** Nagole, Uppal, Secunderabad *(interchange)*, Begumpet, Ameerpet *(interchange)*, Hitech City, Raidurg
- **Red Line (Metro):** Miyapur, Kukatpally, Ameerpet *(interchange)*, MGBS *(interchange)*, Dilsukhnagar, LB Nagar
- **Green Line (Metro):** Secunderabad *(interchange)* ↔ MGBS *(interchange)*
- **Last-Mile Non-Metro Hubs (Bus / Auto):** Mehdipatnam, Charminar

---

## 8. Setup & Run Instructions (Local Live Demo)

```powershell
# 1. Clone the repository
git clone https://github.com/yash1nth2007-bit/hyderabad-commute-optimizer.git
cd hyderabad-commute-optimizer

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the interactive Streamlit app
python -m streamlit run app.py
```

Open **`http://localhost:8501`** in your browser *(if port 8501 is busy, run `python -m streamlit run app.py --server.port 8502`)*.

---

## 9. Live Demo Screenshots

- `docs/screenshots/01_heavy_rain_map.png` — Heavy Rain Safety fallback (`MGBS → Charminar`: Auto → TSRTC Bus)
- `docs/screenshots/02_weather_simulator.png` — Live Weather Impact Simulator (`Clear` vs `Rain` vs `Heavy_Rain`)
- `docs/screenshots/03_station_inspector.png` — Interactive Station Inspector & Model Insights

---

## 10. Quick Viva Q&A

- **Why is A\* better than UCS here?** UCS ignores weather, traffic, and heuristics, so it picks shorter road distances that get slowed down by rain/traffic (e.g., `Miyapur → LB Nagar` takes `141.7 min` via Bus vs `79.7 min` via A\* Red Line Metro).
- **Why is our A\* heuristic admissible?** `h(n) = haversine_km / 0.85` assumes a constant straight-line speed of 51 km/h, which is faster than every transit link in the KB—so `h(n)` never overestimates true travel time (`0` violations across all 36 edges).
- **How is this true Forward Chaining?** Rules `R6` and `R7` fire on *newly derived facts* (`economy_mode`, `avoid_auto`, `minimize_transfers`) produced by earlier rules (`R1`–`R4`) across multiple inference passes.
- **What happens when A\* violates a constraint?** The CSP checker marks it `FAIL` and lists exact violations, then the Backtracking solver finds the fastest valid alternative (e.g., switching open Auto to TSRTC Bus in `Heavy_Rain`).

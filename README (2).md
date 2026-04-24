# Ethical Drone Delivery Simulation — Streamlit Web App

A browser-based interactive simulation demonstrating multi-objective optimization for drone delivery routes. Built for *Ethics of Robotics in Automation*.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Deploy to Streamlit Community Cloud (free)

This is how your classmates can use the simulation without installing anything — they just click a URL.

### Step-by-step

1. **Create a GitHub account** at [github.com](https://github.com) if you don't have one.

2. **Create a new public repository.** Name it something like `drone-ethics-sim`. Don't initialize with a README.

3. **Upload the three files** to the repo:
   - `app.py`
   - `requirements.txt`
   - `README.md` (this file, optional but good practice)

   You can do this through the GitHub web interface: on your empty repo page, click "uploading an existing file" and drag all three in.

4. **Go to [share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.

5. Click **"New app"**.
   - Repository: select your new repo
   - Branch: `main`
   - Main file path: `app.py`
   - App URL (optional): pick something memorable like `drone-ethics-sim`

6. Click **"Deploy"**. Takes about 2-3 minutes the first time.

7. You now have a public URL like `https://drone-ethics-sim.streamlit.app` that anyone can visit.

### Updating the app

Any time you push changes to the GitHub repo, Streamlit Cloud will automatically redeploy.

## Features

- **4 ethical weight sliders** — Carbon, Safety, Equity, Privacy
- **4 stakeholder persona presets** — Profit-First through Community Resident
- **Numeric start/goal input** — choose any two cells on the 30×30 grid
- **Regenerate map** — fresh urban layout with randomized income distribution
- **Multi-drop routes** — simulate a 5-stop delivery round trip
- **Simulate Day** — run 50 random deliveries and view cumulative burden heatmap
- **Income overlay** — red (low-income) / blue (high-income) heatmap
- **Mission metrics** — distance, energy, carbon, safety, equity, privacy, Gini
- **J-Curve plot** — efficiency vs. equity weight tradeoff

## Academic context

The simulation is grounded in environmental-justice and multi-objective-optimization literature. Key references include Zhang et al. (2024) on UAV urban equity; Lebed et al. (2023) on Zipline Rwanda; and Brynjolfsson & McAfee (2014) on the Productivity J-Curve.

See the full proposal for citations and theoretical framing.

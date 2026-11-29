import json

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch

from src.model import CrystalDiffusionModel

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="CrystalDiff: equivariant denoising of perovskite units",
    layout="wide",
    page_icon="💎",
    initial_sidebar_state="expanded"
)

# --- SIDEBAR: CONTROLS & INFO ---
with st.sidebar:
    st.title("💎 CrystalDiff Controls")

    st.markdown("### 1. Select Chemistry")
    target_atom = st.selectbox(
        "Choose A-Site Cation",
        ["Ca (Calcium)", "Sr (Strontium)", "Ba (Barium)", "Pb (Lead)"],
        index=1,
        help="The large cation on the A site of the ABO3 perovskite."
    )

    st.markdown("### 2. Denoising Settings")
    steps = st.slider("Denoising Steps", 10, 100, 50, help="Number of refinement steps from noise to structure.")
    noise_scale = st.slider("Initial Noise", 0.5, 2.0, 1.0, help="Spread of the random starting positions.")

    st.divider()

    st.markdown("### 🧠 How it Works")
    st.info("""
    **Iterative denoising:**
    The model starts from random 3D positions and repeatedly moves the atoms towards its prediction
    of a clean structure.

    **E(n)-equivariance:**
    A graph neural network written from scratch (EGNN). Rotating or shifting the input rotates or
    shifts the output in the same way.
    """)

    st.markdown("---")
    st.caption(
        "Built with PyTorch & Streamlit by Aditya. Limitations: 5-atom units without a periodic cell, "
        "no property conditioning. Follow-up with periodic crystals and benchmarks: "
        "[flow-matching-from-scratch](https://github.com/adiManethia/flow-matching-from-scratch)"
    )

# --- MAIN PAGE ---
st.title("💎 CrystalDiff: Equivariant Denoising of Perovskite Units")
st.markdown("""
An **E(3)-equivariant graph neural network** turns random points into the 5-atom unit of a
**perovskite oxide ($ABO_3$)**. It was trained on stable 5-atom ABO3 structures from the
**Materials Project** database.
""")

# Map selection to Atomic Number
atom_map = {
    "Ca (Calcium)": 20, "Sr (Strontium)": 38,
    "Ba (Barium)": 56, "Pb (Lead)": 82
}
selected_z = atom_map[target_atom]
formula_display = f"{target_atom.split()[0]}TiO₃"


# --- HELPER FUNCTIONS ---
@st.cache_resource
def load_model():
    device = torch.device("cpu")
    model = CrystalDiffusionModel()
    try:
        model.load_state_dict(torch.load("model_weights.pth", map_location=device))
        model.eval()
        return model, device
    except FileNotFoundError:
        return None, None


def calculate_metrics(pos, z):
    """Average distance from the Ti atom to the three O atoms."""
    ti_idx = [i for i, atom in enumerate(z) if atom == 22]
    o_idx = [i for i, atom in enumerate(z) if atom == 8]

    if not ti_idx or not o_idx:
        return 0.0

    ti_pos = pos[ti_idx[0]]
    dists = [np.linalg.norm(ti_pos - pos[o]) for o in o_idx]
    return np.mean(dists)


def make_view(pos, z, height=500):
    """Self-contained 3Dmol.js viewer (pinned version; 3Dmol 3.0 broke py3Dmol's loader)."""
    xyz_str = f"{len(pos)}\nGenerated\n"
    for i in range(len(pos)):
        elem = "O" if z[i] == 8 else "Ti" if z[i] == 22 else target_atom.split()[0]
        xyz_str += f"{elem} {pos[i, 0]:.4f} {pos[i, 1]:.4f} {pos[i, 2]:.4f}\n"
    return f"""
<div id="viewer" style="width: 100%; height: {height}px; position: relative;"></div>
<script src="https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js"></script>
<script>
  const v = $3Dmol.createViewer(document.getElementById("viewer"), {{backgroundColor: "white"}});
  v.addModel({json.dumps(xyz_str)}, "xyz");
  v.setStyle({{}}, {{sphere: {{scale: 0.25}}, stick: {{radius: 0.1}}}});
  v.zoomTo();
  v.render();
</script>"""


# --- APP LOGIC ---
model, device = load_model()

if model is None:
    st.error("Model weights not found! Please run 'train.py' first.")
    st.stop()

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("🧪 Setup")
    st.write(f"**Composition:** {formula_display}")
    st.write("**Structure:** 5-atom perovskite unit (non-periodic)")

    if st.button("✨ Generate Structure", type="primary", use_container_width=True):

        # 1. Setup Data
        z = torch.tensor([selected_z, 22, 8, 8, 8], device=device)  # A-site, Ti, O, O, O
        num_atoms = 5

        # Fully connected graph without self-loops
        row = torch.repeat_interleave(torch.arange(num_atoms), num_atoms)
        col = torch.arange(num_atoms).repeat(num_atoms)
        mask = row != col
        edge_index = torch.stack([row[mask], col[mask]], dim=0).to(device)

        # 2. Denoising loop
        x = torch.randn(num_atoms, 3, device=device) * noise_scale

        progress_bar = st.progress(0)
        status = st.empty()

        dt = 1.0 / steps
        for i in range(steps):
            t_val = 1.0 - (i * dt)
            t_tensor = torch.tensor([[t_val]], device=device)

            with torch.no_grad():
                x_pred = model(x, z, t_tensor, edge_index)

            # move 10% of the way towards the predicted clean structure
            x = x + (x_pred - x) * 0.1

            if i % 5 == 0:
                progress_bar.progress(i / steps)
                status.text(f"Denoising... Step {i}/{steps}")

        progress_bar.progress(1.0)
        status.success("Done!")

        # 3. Keep the result on screen
        st.session_state['generated_pos'] = x.numpy()
        st.session_state['generated_z'] = z.numpy()

with col2:
    st.subheader("⚛️ 3D Visualization")

    if 'generated_pos' in st.session_state:
        pos = st.session_state['generated_pos']
        z = st.session_state['generated_z']

        avg_bond = calculate_metrics(pos, z)

        m1, m2 = st.columns(2)
        m1.metric("Avg Ti-O distance", f"{avg_bond:.3f} Å")

        # Simple bond-length check (not a stability calculation)
        if 1.8 < avg_bond < 2.2:
            m2.success("✅ Ti–O distance in typical range")
        else:
            m2.warning("⚠️ Ti–O distance outside typical range")

        components.html(make_view(pos, z), height=510)
        st.caption("Drag to rotate, scroll to zoom. Typical Ti–O bond length in titanate perovskites: about 1.95 Å.")

    else:
        st.info("👈 Choose the A-site cation and click 'Generate Structure'.")
        st.markdown("""
        <div style="text-align: center; padding: 50px; border: 2px dashed #444; border-radius: 10px; margin-top: 20px;">
            <h1 style="color: #666;">🧊</h1>
            <p style="color: #888;">Waiting for generation...</p>
        </div>
        """, unsafe_allow_html=True)

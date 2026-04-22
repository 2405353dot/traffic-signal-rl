import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Traffic Signal RL System", layout="wide")

st.title("Traffic Signal Optimization (Reinforcement Learning)")
st.caption("Decision Systems + RL for Smart Traffic Control")

# -----------------------------
# PARAMETERS
# -----------------------------
st.sidebar.header("Simulation Settings")

episodes = st.sidebar.slider("Training Episodes", 100, 1000, 300)
steps = st.sidebar.slider("Steps per Episode", 20, 100, 50)
epsilon = st.sidebar.slider("Exploration (epsilon)", 0.0, 1.0, 0.2)

# -----------------------------
# ENVIRONMENT
# -----------------------------
def step(ns, ew, signal, action):
    if action == 1:
        signal = 1 - signal

    ns += np.random.randint(0, 3)
    ew += np.random.randint(0, 3)

    if signal == 0:
        ns = max(0, ns - 2)
    else:
        ew = max(0, ew - 2)

    reward = -(ns + ew)
    return ns, ew, signal, reward

def get_state(ns, ew, signal):
    return min(ns,10), min(ew,10), signal

# -----------------------------
# TRAINING BUTTON
# -----------------------------
if st.button("Train RL Agent 🚀"):

    q_table = np.zeros((11,11,2,2))
    rewards = []

    alpha = 0.1
    gamma = 0.9

    for ep in range(episodes):
        ns = np.random.randint(0,6)
        ew = np.random.randint(0,6)
        signal = np.random.randint(0,2)

        total_reward = 0

        for t in range(steps):
            state = get_state(ns, ew, signal)

            if np.random.rand() < epsilon:
                action = np.random.randint(0,2)
            else:
                action = np.argmax(q_table[state])

            ns2, ew2, signal2, reward = step(ns, ew, signal, action)
            next_state = get_state(ns2, ew2, signal2)

            q_table[state][action] += alpha * (
                reward + gamma * np.max(q_table[next_state]) - q_table[state][action]
            )

            ns, ew, signal = ns2, ew2, signal2
            total_reward += reward

        rewards.append(total_reward)

    st.success("Training Completed ✅")

    # -----------------------------
    # PLOT LEARNING CURVE
    # -----------------------------
    fig, ax = plt.subplots()
    ax.plot(rewards)
    ax.set_title("Learning Curve")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    st.pyplot(fig)

    # -----------------------------
    # DEMO SIMULATION
    # -----------------------------
    st.subheader("Live Simulation")

    ns, ew, signal = 3, 4, 0

    for i in range(10):
        state = get_state(ns, ew, signal)
        action = np.argmax(q_table[state])

        ns, ew, signal, reward = step(ns, ew, signal, action)

        st.write(f"Step {i+1}: NS={ns}, EW={ew}, Signal={'NS' if signal==0 else 'EW'}")

    st.info("Agent learns to reduce total waiting time 🚦")
import time
from pathlib import Path

import requests
import streamlit as st
import yaml
from crewai import Agent, Crew, LLM, Process, Task

# ── Page config ────────────────────────────────────────────────
st.set_page_config(page_title="CrewAI Delegation Chat", page_icon="🤖", layout="wide")

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
CONFIG_DIR = BASE_DIR / "config"
AGENTS_YAML = CONFIG_DIR / "agents.yaml"
TASKS_YAML = CONFIG_DIR / "tasks.yaml"

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"

# ── YAML loading ──────────────────────────────────────────────
@st.cache_data
def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

agents_config = load_yaml(AGENTS_YAML)
tasks_config = load_yaml(TASKS_YAML)

# ── Ollama helpers ─────────────────────────────────────────────
def get_ollama_models(base_url):
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=3)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        return []

def build_llm(model, base_url, temperature=0.2):
    return LLM(model=f"ollama/{model}", base_url=base_url, temperature=temperature)

# ── Agent builder ──────────────────────────────────────────────
def build_agent(cfg, llm):
    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        llm=llm,
        verbose=True,
        allow_delegation=cfg.get("allow_delegation", False),
        max_iter=cfg.get("max_iter", 5),
        max_retry_limit=cfg.get("max_retry_limit", 2),
        respect_context_window=True,
        use_system_prompt=True,
    )

# ── Task builder ───────────────────────────────────────────────
def build_manager_task(chat_history, user_prompt):
    cfg = tasks_config["analytics_manager_task"]
    return Task(
        description=cfg["description"].format(
            chat_history=chat_history,
            user_prompt=user_prompt
        ),
        expected_output=cfg["expected_output"],
    )

# ── Crew runner ────────────────────────────────────────────────
def run_crew(user_prompt, chat_history, model, base_url, temperature):
    llm = build_llm(model, base_url, temperature)

    supervisor = build_agent(agents_config["supervisor_agent"], llm)
    scientist = build_agent(agents_config["data_scientist_agent"], llm)
    analyst = build_agent(agents_config["data_analyst_agent"], llm)

    manager_task = build_manager_task(chat_history, user_prompt)

    crew = Crew(
        agents=[scientist, analyst],
        tasks=[manager_task],
        manager_agent=supervisor,
        process=Process.hierarchical,
        verbose=True,
    )

    result = crew.kickoff()
    # Extract raw output
    if hasattr(result, "raw"):
        return result.raw
    elif hasattr(result, "final_output"):
        return result.final_output
    return str(result)

# ── Session state ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    ollama_url = st.text_input("Ollama URL", value=DEFAULT_OLLAMA_URL)

    models = get_ollama_models(ollama_url)
    if models:
        selected_model = st.selectbox("Model", models, index=models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0)
        st.success("Ollama connected")
    else:
        selected_model = st.text_input("Model (pull first)", value=DEFAULT_MODEL)
        st.warning("Ollama not detected")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    st.divider()
    st.markdown("### Agents")
    st.write("👨‍💼 Supervisor")
    st.write("🧠 Data Scientist")
    st.write("📊 Data Analyst")

# ── Main UI ────────────────────────────────────────────────────
st.title("🤖 CrewAI Native Delegation Chat")
st.markdown("Multi‑agent system using hierarchical delegation.")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Ask your analytics crew..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build chat history
    chat_history = "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.messages[-10:]])

    with st.chat_message("assistant", avatar="🤖"):
        with st.status("Running CrewAI delegation...", expanded=True) as status:
            st.write("💭 Supervisor is planning...")
            try:
                start = time.time()
                response = run_crew(
                    user_prompt=prompt,
                    chat_history=chat_history,
                    model=selected_model,
                    base_url=ollama_url,
                    temperature=temperature,
                )
                elapsed = time.time() - start
                st.write(f"✅ Completed in {elapsed:.2f}s")
                status.update(label="Done", state="complete", expanded=False)
            except Exception as e:
                st.error(f"Error: {e}")
                response = f"Something went wrong:\n```\n{e}\n```\nMake sure Ollama is running and model `{selected_model}` is pulled."

        st.markdown("### Final Response")
        st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})
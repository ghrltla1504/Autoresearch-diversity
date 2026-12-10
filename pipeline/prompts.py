"""Prompts, output schemas and paradigm definitions used for summarizing and labeling."""

# --- two-sentence summary (summarizer: Gemma 4 31B) ---
SUMMARY_SYSTEM = ("You read one machine-learning research proposal. State (1) the problem it addresses and (2) the core method it proposes, "
                  "one sentence each. Describe the substance, not the wording, and do not copy the title.")
SUMMARY_SCHEMA = {"type": "object", "properties": {"problem": {"type": "string"}, "method": {"type": "string"}}, "required": ["problem", "method"]}


def paper_text(title, abstract):
    """Input of the summarizer for a human paper."""
    return f"Title: {title}\nAbstract: {abstract}"


def idea_text(idea, fields=("Title", "Short Hypothesis", "Abstract", "Experiments")):
    """Input of the summarizer for an AI idea. The title-and-abstract check uses fields=("Title", "Abstract")."""
    return "\n".join(f"{k}: {idea.get(k, '')}" for k in fields)


# --- paradigm labels (judges: Qwen3.5 122B and Gemma 4 31B) ---
PARADIGM = {
    "Synthesis / Unification": "integrates or reconciles separate literatures, mechanisms, theories, evidence streams, or methods",
    "Relax / Extend Scope": "makes prior work apply under broader, noisier, weaker-assumption, or more realistic settings",
    "Robustification": "reduces failure, brittleness, risk, uncertainty, bias, unreliability, or trustworthiness problems",
    "Formal Derivation": "introduces a theory, theorem, bound, objective, proof, taxonomy, or conceptual formulation",
    "Empirical Mapping": "builds or applies measurements, benchmarks, datasets, diagnostics, empirical maps, or comparative studies",
    "Artifact / System": "constructs a concrete tool, platform, software system, device, material, prototype, or workflow",
    "Optimization / Search": "uses optimization, search, tuning, screening, selection, allocation, scaling, or efficiency strategy",
}
LABEL_SYSTEM = "You label machine learning research proposals. Use only the proposal."
LABEL_SCHEMA = {"type": "object",
                "properties": {"primary": {"type": "string", "enum": list(PARADIGM)}, "secondary": {"type": "string", "enum": list(PARADIGM)}},
                "required": ["primary", "secondary"]}
LABEL_REMINDER = "\n\nYour two labels were the same. primary and secondary must be two different PARADIGMs."


def label_prompt(problem, method):
    defs = "\n".join(f"- {k}: {v}" for k, v in PARADIGM.items())
    return f"""Label the proposal with two PARADIGMs (what kind of research move the proposal makes): primary is the one that fits best, secondary is the one that fits second best. They must be different.

PARADIGM:
{defs}

PROPOSAL:
Problem: {problem}
Method: {method}"""

"""LangChain pipeline: raw dialogue -> diarization -> structured patient-info extraction.

Both steps call a chat model through `_build_llm()`, using `with_structured_output`
so each call's response is parsed directly into the matching Pydantic model
(DiarizedConversation, then PatientInfo).

The model provider is swappable via the LLM_PROVIDER env var, so you can point
this at Gemini, Groq, Grok (xAI), a local Ollama model, or OpenAI without
touching the chain logic.
"""
import os

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from models import DiarizedConversation, PatientInfo, SpeakerType, DialogueTag

SUPPORTED_PROVIDERS = ("gemini", "groq", "grok", "ollama", "openai")


def _build_llm(temperature: float = 0.0) -> BaseChatModel:
    """Instantiate a chat model based on the LLM_PROVIDER env var.

    Provider -> env vars used:
      gemini  -> GOOGLE_API_KEY, GEMINI_MODEL   (default: gemini-2.0-flash)
      groq    -> GROQ_API_KEY,   GROQ_MODEL     (default: llama-3.3-70b-versatile)
      grok    -> XAI_API_KEY,    XAI_MODEL      (default: grok-2-latest)
      ollama  -> OLLAMA_MODEL (default: llama3.1), OLLAMA_BASE_URL (default: http://localhost:11434)
      openai  -> OPENAI_API_KEY, OPENAI_MODEL   (default: gpt-4o-mini)
    """
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        return ChatGoogleGenerativeAI(model=model, temperature=temperature)

    if provider == "groq":
        from langchain_groq import ChatGroq

        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        return ChatGroq(model=model, temperature=temperature)

    if provider == "grok":
        from langchain_xai import ChatXAI

        model = os.getenv("XAI_MODEL", "grok-2-latest")
        return ChatXAI(model=model, temperature=temperature)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        model = os.getenv("OLLAMA_MODEL", "llama3.1")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return ChatOllama(model=model, temperature=temperature, base_url=base_url)

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(model=model, temperature=temperature)

    raise ValueError(
        f"Unknown LLM_PROVIDER '{provider}'. Supported values: {', '.join(SUPPORTED_PROVIDERS)}"
    )


def _with_structured_output(llm: BaseChatModel, schema):
    """Wrap with_structured_output, allowing an override method for models/
    providers that don't support the default (tool-calling) strategy - e.g.
    some local Ollama models need method="json_schema" or "json_mode".
    Set STRUCTURED_OUTPUT_METHOD in the environment to override."""
    method = os.getenv("STRUCTURED_OUTPUT_METHOD")
    if method:
        return llm.with_structured_output(schema, method=method)
    return llm.with_structured_output(schema)


# ---------------------------------------------------------------------------
# Step 1: Diarization
# ---------------------------------------------------------------------------

speaker_types = ", ".join(f"'{member.value}'" for member in SpeakerType)
dialogue_types = ", ".join(f"'{member.value}'" for member in DialogueTag)

DIARIZATION_SYSTEM_PROMPT = f"""You are an expert conversation diarization system.

You will be given a raw transcript of a front-desk phone call in a medical
setting, with no speaker labels.

Split the transcript into ordered turns and label each turn with the correct
speaker: {speaker_types} and dialogue types: {dialogue_types}. By default,
select PatientInfo as the default dialogue tag if ambigous. Preserve each turn's 
original wording as closely as possible - do not summarize, merge, or paraphrase."""

diarization_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", DIARIZATION_SYSTEM_PROMPT),
        ("human", "Transcript:\n\n{dialogue}"),
    ]
)

diarization_llm = _with_structured_output(_build_llm(), DiarizedConversation)
diarization_chain = diarization_prompt | diarization_llm


# ---------------------------------------------------------------------------
# Step 2: Structured patient-info extraction
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM_PROMPT = """You are a medical intake assistant. You will be
given a speaker and dialogue type labelled transcript between a Receptionist and a Patient.
Extract the patient's personal/intake details into the requested structured
format. For the family history, if the cancer type is missing, populate it with 'unknown'.

Only use information the Patient states (or that the Receptionist repeats
back to confirm). If a field is never mentioned, leave it null - never guess
or invent a value."""

extraction_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", EXTRACTION_SYSTEM_PROMPT),
        ("human", "Diarized transcript:\n\n{conversation}"),
    ]
)

extraction_llm = _with_structured_output(_build_llm(), PatientInfo)
extraction_chain = extraction_prompt | extraction_llm


# ---------------------------------------------------------------------------
# Glue + full pipeline
# ---------------------------------------------------------------------------

def format_diarized_conversation(diarized: DiarizedConversation) -> dict:
    """Convert a DiarizedConversation into the input dict the extraction
    prompt expects."""
    lines = [f"{turn.speaker.value}: {turn.text} ({turn.dialogue_tag.value})" for turn in diarized.turns]
    return {"conversation": "\n".join(lines)}


# End-to-end LCEL chain: raw dialogue string -> DiarizedConversation
# -> formatted transcript -> PatientInfo. Useful if you just want the final
# result in one call: full_chain.invoke({"dialogue": raw_text})
full_chain = (
    diarization_chain
    | RunnableLambda(format_diarized_conversation)
    | extraction_chain
)
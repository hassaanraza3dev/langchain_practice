"""Entry point: pick a pre-set dialogue by index, run it through the
diarization + extraction pipeline, and display both stages' output.
"""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from chains import diarization_chain, extraction_chain, format_diarized_conversation, full_chain

DIALOGUES_PATH = Path(__file__).parent / "dialogues.json"


def load_dialogue(index: int) -> str:
    with open(DIALOGUES_PATH, "r", encoding="utf-8") as f:
        dialogues = json.load(f)
    if index < 0 or index >= len(dialogues):
        raise IndexError(
            f"No dialogue at index {index}. Valid range: 0-{len(dialogues) - 1}"
        )
    return dialogues[index]["text"]


def run_pipeline(raw_dialogue: str):
    print("=" * 70)
    print("RAW DIALOGUE")
    print("=" * 70)
    print(raw_dialogue.strip())

    print("\n" + "=" * 70)
    print("STEP 1: Diarization")
    print("=" * 70)

    try:
        diarized = diarization_chain.invoke({"dialogue": raw_dialogue})
    except ValidationError as e:
        print("Diarization failed: LLM returned invalid structured output.")
        print(e)
        return None, None
    except Exception as e:
        print(f"Diarization failed: {e}")
        return None, None

    for turn in diarized.turns:
        print(f"  [{turn.speaker}] {turn.text} [{turn.dialogue_tag}]")

    print("\n" + "=" * 70)
    print("STEP 2: Structured patient-info extraction")
    print("=" * 70)

    extraction_input = format_diarized_conversation(diarized)

    try:
        patient_info = extraction_chain.invoke(extraction_input)
    except ValidationError as e:
        print("Extraction failed: LLM returned invalid PatientInfo.")
        print(e)
        return diarized, None
    except Exception as e:
        print(f"Extraction failed: {e}")
        return diarized, None

    print(patient_info.model_dump_json(indent=2))

    return diarized, patient_info


def run_full_pipeline(raw_dialogue: str):
    print("=" * 70)
    print("FULL PIPELINE OUTPUT")
    print("=" * 70)

    try:
        patient_info = full_chain.invoke({"dialogue": raw_dialogue})
    except ValidationError as e:
        print("Pipeline failed: invalid structured output.")
        print(e)
        return None
    except Exception as e:
        print(f"Pipeline failed: {e}")
        return None

    print(patient_info.model_dump_json(indent=2))
    return patient_info


def main():
    load_dotenv()

    try:
        raw_dialogue = load_dialogue(index = 3)
    except (IndexError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    run_pipeline(raw_dialogue)
    # run_full_pipeline(raw_dialogue)

if __name__ == "__main__":
    main()
"""Entry point: pick a pre-set dialogue by index, run it through the
diarization + extraction pipeline, and display both stages' output.

Usage:
    python main.py --index 0
"""
import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from chains import diarization_chain, extraction_chain, format_diarized_conversation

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
    print("STEP 1: Diarization (Gemini call #1)")
    print("=" * 70)
    diarized = diarization_chain.invoke({"dialogue": raw_dialogue})
    for turn in diarized.turns:
        print(f"  [{turn.speaker}] {turn.text}")

    print("\n" + "=" * 70)
    print("STEP 2: Structured patient-info extraction (Gemini call #2)")
    print("=" * 70)
    extraction_input = format_diarized_conversation(diarized)
    patient_info = extraction_chain.invoke(extraction_input)
    print(patient_info.model_dump_json(indent=2))

    return diarized, patient_info


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Run the receptionist-dialogue diarization + extraction pipeline."
    )
    parser.add_argument(
        "--index", "-i", type=int, default=0,
        help="Index of the dialogue to use from dialogues.json (default: 0)",
    )
    args = parser.parse_args()

    try:
        raw_dialogue = load_dialogue(args.index)
    except (IndexError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    run_pipeline(raw_dialogue)


if __name__ == "__main__":
    main()
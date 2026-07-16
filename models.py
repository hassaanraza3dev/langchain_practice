"""Pydantic models used by the pipeline."""
from typing import List, Optional
from pydantic import BaseModel, Field
from enum import Enum


# can be extended for more speaker types and numbers
class SpeakerType(str, Enum):
    Patient = "Patient"
    Receptionist = "Receptionist"


class DialogueTag(str, Enum):
    PatientInfo = "PatientInfo"
    FamilyHistory = "FamilyHistory"


class DialogueTurn(BaseModel):
    """A single turn in a diarized conversation."""

    speaker: SpeakerType = Field(
        description="Who is speaking in this turn. Receptionist or Patient."
    )
    text: str = Field(description="The verbatim text spoken in this turn.")
    dialogue_tag: DialogueTag = Field(description="The dialogue tag spoken in this turn.")


class DiarizedConversation(BaseModel):
    """A full conversation broken into speaker-labeled turns."""

    turns: List[DialogueTurn] = Field(
        description="Ordered list of speaker-labeled dialogue turns."
    )


class FamilyHistory(BaseModel):
    relationship: str = Field(description="The relationship between the speaker and the family member.")
    cancer_type: str = Field(description="The type of cancer that the family member experienced.")


class PatientInfo(BaseModel):
    """Structured personal / intake details extracted for a patient."""

    full_name: Optional[str] = Field(None, description="Patient's full name.")
    date_of_birth: Optional[str] = Field(
        None, description="Patient's date of birth, as stated in the call."
    )
    phone_number: Optional[str] = Field(
        None, description="Patient's contact phone number."
    )
    address: Optional[str] = Field(None, description="Patient's home address.")
    email: Optional[str] = Field(
        None, description="Patient's email address, if mentioned."
    )
    reason_for_visit: Optional[str] = Field(
        None, description="Why the patient is visiting / chief complaint."
    )
    insurance_provider: Optional[str] = Field(
        None, description="Patient's insurance provider, if mentioned."
    )
    emergency_contact: Optional[str] = Field(
        None, description="Name and/or number of an emergency contact, if mentioned."
    )
    preferred_appointment_time: Optional[str] = Field(
        None, description="Any preferred date/time for the appointment, if mentioned."
    )
    family_history: Optional[List[FamilyHistory]] = Field(
        default_factory=list, description="A list of all family histories associated with this conversation."
    )
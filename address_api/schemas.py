"""Request and response models (they also build the /docs page)."""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from .config import settings

EXAMPLE_ADDRESS = "H. No. 4 Namchi bazaar, Namchi Ward 3, Namchi BAC, Namchi, Sikkim 737126"


# ------------------------------ requests ------------------------------

class ParseRequest(BaseModel):
    address: str = Field(..., min_length=1, max_length=settings.max_address_length,
                         examples=[EXAMPLE_ADDRESS])
    model: Optional[str] = Field(None, description=f"Ollama model. Default: {settings.default_model}",
                                 examples=[settings.default_model])

    @field_validator("address")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("address is empty")
        return v.strip()


class BatchParseRequest(BaseModel):
    addresses: List[str] = Field(..., min_length=1, max_length=settings.max_batch_size,
                                 examples=[[EXAMPLE_ADDRESS, "Village Kitam, PO Namchi, Namchi District, Sikkim"]])
    model: Optional[str] = Field(None, examples=[settings.default_model])

    @field_validator("addresses")
    @classmethod
    def check_items(cls, v):
        cleaned = []
        for i, a in enumerate(v):
            if not isinstance(a, str) or not a.strip():
                raise ValueError(f"addresses[{i}] is empty")
            if len(a) > settings.max_address_length:
                raise ValueError(f"addresses[{i}] is longer than {settings.max_address_length} characters")
            cleaned.append(a.strip())
        return cleaned


# ------------------------------ responses ------------------------------

class ParsedAddress(BaseModel):
    # 10 main keys
    state: Optional[str] = None
    district: Optional[str] = None
    sub_district: Optional[str] = None
    village: Optional[str] = None
    pincode: Optional[str] = None
    house_number: Optional[str] = None
    ward: Optional[str] = None
    zila_panchayat: Optional[str] = None
    gram_panchayat: Optional[str] = None
    block: Optional[str] = None
    # additional keys
    care_of: Optional[str] = None
    flat: Optional[str] = None
    quarter: Optional[str] = None
    shop: Optional[str] = None
    room: Optional[str] = None
    plot: Optional[str] = None
    floor: Optional[str] = None
    building_name: Optional[str] = None
    road: Optional[str] = None
    landmark: Optional[str] = None
    bazar: Optional[str] = None
    municipality: Optional[str] = None
    post_office: Optional[str] = None
    locality: List[str] = []


class ParseResponse(BaseModel):
    input_address: str
    parsed_address: ParsedAddress
    flags: List[str] = Field(default_factory=list, description="What the validation corrected")
    tags: List[str] = Field(default_factory=list, description="Address category tags, e.g. abbreviated_floor, legacy_district_name, missing_commas")
    lgd: Optional[Dict[str, Any]] = Field(
        None, description="District / sub-district / state found in the LGD tables, with "
                          "confidence and evidence (see lgd_lookup.py)")
    model: str
    time_ms: int


class BatchItem(BaseModel):
    input_address: str
    success: bool
    parsed_address: Optional[ParsedAddress] = None
    flags: List[str] = []
    tags: List[str] = []
    lgd: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    time_ms: int


class BatchParseResponse(BaseModel):
    model: str
    total: int
    succeeded: int
    failed: int
    results: List[BatchItem]


class HealthResponse(BaseModel):
    status: str                 # "ok" or "degraded"
    ollama_reachable: bool
    default_model: str
    default_model_installed: bool
    installed_models: List[str]


class ErrorResponse(BaseModel):
    error: str
    detail: str

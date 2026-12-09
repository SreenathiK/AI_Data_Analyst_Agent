
from pydantic import BaseModel, Field


class AgentResponse(BaseModel):
    answer: str = Field(
        description="The final answer to the user's data analysis question."
    )

    generate_pdf: bool = Field(
        description="True only when the user explicitly requests a downloadable PDF report."
    )

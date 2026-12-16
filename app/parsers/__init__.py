from dataclasses import dataclass, field


@dataclass
class Block:
    kind: str
    content: str
    page: int
    section: str = ""
    rows: list[list[str]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.content

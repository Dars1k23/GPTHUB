"""Semantic selection over the current user's Open WebUI catalog and enabled tools."""
from collections import OrderedDict
from hashlib import sha256

import numpy as np
from pydantic import BaseModel, Field

from . import diagram, fetch_url, render_visualization, search_web


NAME = "view_skill"
TOP_K = 3
TOOL_DESCRIPTIONS = {
    search_web.NAME: "Найти свежие сведения в интернете, проверить факт по источникам, узнать последние новости.",
    fetch_url.NAME: "Открыть конкретную ссылку, прочитать и разобрать статью или документацию на веб-странице.",
    render_visualization.NAME: (
        "Построить интерактивный график, калькулятор или симуляцию. "
        "Превратить скриншот в схему с кликабельными блоками. Изменить предыдущую визуализацию."
    ),
}


class Skill(BaseModel):
    id: str = Field(min_length=1)
    name: str
    description: str


def arguments(args):
    skill_id = args.get("id")
    if not isinstance(skill_id, str) or not skill_id.strip():
        raise ValueError("Нужен ID скилла")
    return {"id": skill_id}


def loader(candidates):
    """Expose the short list as a constrained native function, never the full instructions."""
    descriptions = "\n".join(
        f"{skill.id} — {skill.name}. {skill.description[:600]}" for skill in candidates
    )
    return {"type": "function", "function": {
        "name": NAME,
        "description": "Прочитать инструкции подходящего скилла по ID. Доступные скиллы:\n" + descriptions,
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "string", "enum": [skill.id for skill in candidates]}},
            "required": ["id"],
        },
    }}


class SkillIndex:
    """Called on the RAG worker. Only vectors of descriptions are cached, never queries."""

    def __init__(self, model):
        self.model = model
        self.vectors = OrderedDict()
        self._vectors(TOOL_DESCRIPTIONS.values())
        self.diagram_examples = self._vectors(diagram.DRAW + diagram.OTHER)

    def _vectors(self, texts):
        keys = [sha256(text.encode()).digest() for text in texts]
        missing = {key: text for key, text in zip(keys, texts) if key not in self.vectors}
        if missing:
            self.vectors.update(zip(missing, self.model.embed_texts(list(missing.values())), strict=True))
        for key in keys:
            self.vectors.move_to_end(key)
        matrix = np.stack([self.vectors[key] for key in keys])
        while len(self.vectors) > 1024:
            self.vectors.popitem(last=False)
        return matrix

    def rank(self, query, catalog, tools, has_image=False):
        candidates = [
            (name, description) for name, description in TOOL_DESCRIPTIONS.items() if name in tools
        ]
        if NAME in tools:
            candidates.extend((skill, f"{skill.name}\n{skill.description}") for skill in catalog)
        if not candidates:
            return [], False

        matrix = self._vectors([text for _, text in candidates])
        vector = self.model.embed_query(query)
        scores = matrix @ vector
        order = np.argsort(-scores, kind="stable")
        ranked = [(candidates[i][0], float(scores[i])) for i in order]
        draw = has_image and render_visualization.NAME in tools and diagram.requested(vector, self.diagram_examples)
        return ranked, draw

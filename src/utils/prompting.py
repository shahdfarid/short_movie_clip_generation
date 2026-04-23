from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PromptBuildResult:
    original_prompt: str
    final_prompt: str
    negative_prompt: str
    notes: str


def build_prompt(
    prompt: str,
    prompt_suffix: str,
    negative_prompt: str,
    preserve_original_prompt: bool = True,
) -> PromptBuildResult:
    prompt = " ".join(prompt.strip().split())
    if not prompt:
        raise ValueError("Prompt is empty.")

    pieces = [prompt] if preserve_original_prompt else []
    pieces.append(prompt_suffix.strip())
    final_prompt = ", ".join([part for part in pieces if part])

    notes = (
        "Semantic enhancement adds structured cinematic descriptors intended to improve "
        "text-video alignment and preserve subject consistency."
    )
    return PromptBuildResult(
        original_prompt=prompt,
        final_prompt=final_prompt,
        negative_prompt=negative_prompt.strip(),
        notes=notes,
    )

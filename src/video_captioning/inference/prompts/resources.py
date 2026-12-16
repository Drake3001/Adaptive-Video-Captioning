"""Read Markdown prompts from the source tree or installed package."""

from importlib.resources import files
from importlib.resources.abc import Traversable


def prompt_directory(group: str) -> Traversable:
    return files(__package__).joinpath(group)


def markdown_names(directory: Traversable) -> list[str]:
    return sorted(
        entry.name.removesuffix(".md")
        for entry in directory.iterdir()
        if entry.is_file() and entry.name.endswith(".md")
    )

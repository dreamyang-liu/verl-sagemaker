"""Extensible hook system for preprocessing LLM message content."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field

ContentHook = Callable[[str], str]


@dataclass
class HookEntry:
    hook: ContentHook
    priority: int
    name: str


@dataclass
class ContentHookRegistry:
    """Registry for content hooks. Lower priority runs first."""

    _hooks: list[HookEntry] = field(default_factory=list)

    def register(self, hook: ContentHook, priority: int = 100, name: str | None = None) -> ContentHook:
        self._hooks.append(HookEntry(hook=hook, priority=priority, name=name or hook.__name__))
        self._hooks.sort(key=lambda e: e.priority)
        return hook

    def unregister(self, hook_or_name: ContentHook | str) -> bool:
        for i, entry in enumerate(self._hooks):
            if entry.hook is hook_or_name or entry.name == hook_or_name:
                self._hooks.pop(i)
                return True
        return False

    def apply(self, content: str) -> str:
        for entry in self._hooks:
            content = entry.hook(content)
        return content

    def list_hooks(self) -> list[tuple[str, int]]:
        return [(e.name, e.priority) for e in self._hooks]

    def clear(self) -> None:
        self._hooks.clear()


_registry = ContentHookRegistry()


def register_content_hook(hook: ContentHook | None = None, *, priority: int = 100, name: str | None = None):
    """Register a hook. Can be used as @register_content_hook or @register_content_hook(priority=10)."""
    if hook is not None:
        return _registry.register(hook, priority, name)
    return lambda fn: _registry.register(fn, priority, name)


def unregister_content_hook(hook_or_name: ContentHook | str) -> bool:
    return _registry.unregister(hook_or_name)


def list_content_hooks() -> list[tuple[str, int]]:
    return _registry.list_hooks()


def clear_content_hooks() -> None:
    _registry.clear()


# Built-in hooks
_THINK_BLOCK = re.compile(r"<think(?:anywhere)?\b[^>]*>.*?</think(?:anywhere)?>", flags=re.DOTALL | re.IGNORECASE)
_THINK_ANY_TAG = re.compile(r"</?think(?:anywhere)?\b[^>]*>", flags=re.IGNORECASE)


@register_content_hook(priority=10, name="strip_thinkanywhere")
def strip_thinkanywhere_tags(content: str) -> str:
    # 1) Remove paired <think>/<thinkanywhere> blocks (tag + content)
    content = _THINK_BLOCK.sub("", content)
    # 2) Remove any orphan/unpaired tags
    content = _THINK_ANY_TAG.sub("", content)
    # 3) Collapse blank lines left behind
    lines = [ln for ln in content.splitlines() if ln.strip() != ""]
    return "\n".join(lines)


# High-level API
def preprocess_message_content(content: str | list) -> str | list:
    if isinstance(content, str):
        return _registry.apply(content)
    if isinstance(content, list):
        result = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                result.append({**block, "text": _registry.apply(block["text"])})
            elif isinstance(block, str):
                result.append(_registry.apply(block))
            else:
                result.append(block)
        return result
    return content


def preprocess_message(message: dict) -> dict:
    if "content" not in message or message.get("content") is None:
        return message
    return {**message, "content": preprocess_message_content(message["content"])}

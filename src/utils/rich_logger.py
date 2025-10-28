import logging
from typing import Optional, Dict, Any

try:
    from rich.logging import RichHandler
    from rich.console import Console
    from rich.theme import Theme
    from rich.panel import Panel
    from rich.table import Table
    from rich.rule import Rule
except Exception as e:
    RichHandler = None  # type: ignore
    Console = None  # type: ignore
    Theme = None  # type: ignore


def setup_rich_console_logger(name: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name if name else "rich_console")
    if logger.handlers:
        return logger

    logger.setLevel(level)

    if RichHandler is None:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        return logger

    theme = Theme({
        "logging.level.debug": "dim cyan",
        "logging.level.info": "green",
        "logging.level.warning": "yellow",
        "logging.level.error": "bold red",
        "logging.level.critical": "bold white on red",
    })
    console = Console(theme=theme)
    handler = RichHandler(
        console=console,
        rich_tracebacks=True,
        markup=True,
        show_time=True,
        show_path=False,
        enable_link_path=False,
    )
    handler.setLevel(level)
    formatter = logging.Formatter("%(message)s", datefmt="%H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger


def get_rich_console() -> Optional["Console"]:
    if Console is None or Theme is None:
        return None
    theme = Theme({
        "logging.level.debug": "dim cyan",
        "logging.level.info": "green",
        "logging.level.warning": "yellow",
        "logging.level.error": "bold red",
        "logging.level.critical": "bold white on red",
        "panel.border": "cyan",
        "panel.title": "bold cyan",
        "rule.line": "dim",
    })
    return Console(theme=theme)


def render_panel(console: "Console", title: str, body: str, style: str = "panel.border") -> None:
    if console is None:
        return
    console.print(Panel.fit(body, title=title, border_style=style))


def render_rule(console: "Console", title: str) -> None:
    if console is None:
        return
    console.print(Rule(title))


def render_kv_table(console: "Console", title: str, data: Dict[str, Any]) -> None:
    if console is None:
        return
    table = Table(title=title, show_lines=True, title_style="panel.title")
    table.add_column("Key", style="bold")
    table.add_column("Value")
    for k, v in data.items():
        table.add_row(str(k), str(v))
    console.print(table)



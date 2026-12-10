"""The Textual application: sidebar navigation plus a swappable content pane.

Every capability has a full Textual screen. Non-UI logic (catalog, state,
envfile, onboarding, obs, samples, promptgen) lives in standalone modules.

Under the navigation, the sidebar's "Acting as" pickers choose the customer and
project every library call is tagged with (``call_tags``).
"""

from __future__ import annotations

from textual import on
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.widgets import Footer, Label, ListItem, ListView, Select

from .. import call_tags, clipboard, envfile, obs, state
from .screens.base import CapabilityScreen
from .screens.classification import ClassificationScreen
from .screens.completions import CompletionsScreen
from .screens.conversation import ConversationScreen
from .screens.embeddings import EmbeddingsScreen
from .screens.images import ImagesScreen
from .screens.middleware import MiddlewareScreen
from .screens.observability import ObservabilityScreen
from .screens.providers import ProvidersScreen
from .screens.speech_to_speech import SpeechToSpeechScreen
from .screens.structured import StructuredScreen
from .screens.videos import VideosScreen
from .screens.voice import VoiceScreen

# (label, capability/screen key)
NAV: tuple[tuple[str, str], ...] = (
    ("Completions", "completions"),
    ("Conversation", "conversation"),
    ("Structured responses", "structured"),
    ("Classification", "classification"),
    ("Embeddings", "embeddings"),
    ("Image generation", "images"),
    ("Video generation", "videos"),
    ("Voice (TTS / STT)", "voice"),
    ("Speech-to-speech", "speech_to_speech"),
    ("Middleware", "middleware"),
    ("Observability", "observability"),
    ("Providers & models", "providers"),
)

# The sidebar picker's value for "no tag"; a tag value is never blank.
NO_PICK = ""

SCREENS: dict[str, type[CapabilityScreen]] = {
    "completions": CompletionsScreen,
    "conversation": ConversationScreen,
    "structured": StructuredScreen,
    "classification": ClassificationScreen,
    "embeddings": EmbeddingsScreen,
    "images": ImagesScreen,
    "videos": VideosScreen,
    "voice": VoiceScreen,
    "speech_to_speech": SpeechToSpeechScreen,
    "middleware": MiddlewareScreen,
    "observability": ObservabilityScreen,
    "providers": ProvidersScreen,
}


class SampleApp(App):
    CSS_PATH = "styles.tcss"
    TITLE = "ai-api-unified sample"
    BINDINGS = [
        ("q", "quit", "Quit"),
        ("c", "nav('completions')", "Completions"),
        ("e", "nav('embeddings')", "Embeddings"),
        ("p", "nav('providers')", "Providers"),
        ("o", "toggle_obs", "Obs pane"),
        ("y", "copy_result", "Copy result"),
    ]

    def compose(self) -> ComposeResult:
        with Horizontal(id="main"):
            with Vertical(id="sidebar"):
                yield Label("ai-api-unified", id="sidebar-title")
                items = [ListItem(Label(label)) for label, _key in NAV]
                yield ListView(*items, id="nav")
                yield Label("Acting as", id="acting-as")
                for spec in call_tags.SPECS:
                    yield Label(spec.label, classes="pick-label")
                    yield Select(
                        [(f"no {spec.label}", NO_PICK)],
                        value=NO_PICK,
                        allow_blank=False,
                        id=f"pick-{spec.tag}",
                        classes="tag-pick",
                    )
            yield Container(id="content")
        yield Footer()

    def on_mount(self) -> None:
        envfile.ensure_env_file()
        envfile.reload_env()
        obs.install()
        self._log_path = obs.enable_file_logging()
        # The pickers read .env, which is loaded only now.
        self.refresh_tag_pickers()
        self.show_screen("completions")

    # ── caller tags ──────────────────────────────────────────────────

    def refresh_tag_pickers(self) -> None:
        """Reload the sidebar pickers from the configured lists and picks."""
        for spec in call_tags.SPECS:
            select = self.query_one(f"#pick-{spec.tag}", Select)
            options = [(f"no {spec.label}", NO_PICK)]
            options += [(value, value) for value in call_tags.values(spec)]
            select.set_options(options)
            select.value = call_tags.current(spec) or NO_PICK

    @on(Select.Changed, ".tag-pick")
    def _tag_picked(self, event: Select.Changed) -> None:
        # Rebuilding the options posts a Changed for the interim value too;
        # by the time it arrives the picker holds the final one, so skip it.
        if event.value != event.select.value:
            return
        spec = next(s for s in call_tags.SPECS if event.select.id == f"pick-{s.tag}")
        value = str(event.value) if event.value not in (NO_PICK, Select.BLANK) else None
        if value == call_tags.current(spec):
            return
        call_tags.select(spec, value)
        tags = call_tags.current_tags()
        if tags:
            shown = ", ".join(f"{name}={value}" for name, value in tags.items())
            self.notify(f"New calls are tagged {shown}.")
        else:
            self.notify("New calls carry no customer or project tag.")

    # ── navigation ───────────────────────────────────────────────────

    @on(ListView.Selected, "#nav")
    def _nav_selected(self, event: ListView.Selected) -> None:
        index = event.list_view.index
        if index is not None and 0 <= index < len(NAV):
            self.show_screen(NAV[index][1])

    def action_nav(self, key: str) -> None:
        self.show_screen(key)

    def action_toggle_obs(self) -> None:
        """Expand/collapse the current screen's observability pane."""
        from textual.css.query import NoMatches
        from textual.widgets import Collapsible

        try:
            screen = self.query_one("#content", Container).query_one(CapabilityScreen)
            panel = screen.query_one("#obs-panel", Collapsible)
        except NoMatches:
            return
        if panel.collapsed:
            # Expand and scroll into view via the screen's shared reveal path.
            screen.reveal_obs_panel()
        else:
            panel.collapsed = True

    def action_copy_result(self) -> None:
        """Copy the current screen's result text (errors included) to the clipboard."""
        from textual.css.query import NoMatches

        try:
            screen = self.query_one("#content", Container).query_one(CapabilityScreen)
        except NoMatches:
            return
        text = getattr(screen, "_last_result", "")
        if not text:
            self.notify("Nothing to copy yet.", severity="warning")
            return
        if clipboard.copy_to_clipboard(text):
            self.notify("Copied result to the clipboard.")
        else:
            # No OS clipboard tool found (e.g. headless/SSH). Fall back to the
            # terminal's OSC 52 clipboard, which works only where supported.
            self.copy_to_clipboard(text)
            self.notify(
                "Sent to the terminal clipboard (OSC 52); paste may not work " "in every terminal.",
                severity="warning",
            )

    def show_screen(self, key: str) -> None:
        content = self.query_one("#content", Container)
        content.remove_children()
        content.mount(self._build_screen(key))
        # Keep the sidebar highlight in sync however navigation was triggered.
        index = next((i for i, (_, nav_key) in enumerate(NAV) if nav_key == key), None)
        if index is not None:
            nav = self.query_one("#nav", ListView)
            if nav.index != index:
                nav.index = index

    def _build_screen(self, key: str) -> CapabilityScreen:
        return SCREENS[key]()

    # ── readiness ────────────────────────────────────────────────────

    def ensure_capability_ready(self, capability_key: str) -> bool:
        """True when the capability's engine is selected and its provider has
        credentials. Onboarding itself happens on the Providers screen.

        A ready capability whose saved model is retired is switched to the
        engine's default first, with a notice, so the call can succeed."""
        if not state.capability_ready(capability_key):
            return False
        healed = state.heal_retired_model(capability_key)
        if healed is not None:
            old, new = healed
            self.notify(f"{old} is retired; switched to {new}.", severity="warning")
        return True


def main() -> None:
    SampleApp().run()


if __name__ == "__main__":
    main()

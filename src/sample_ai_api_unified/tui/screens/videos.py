"""Video generation screen: blocking generate with a cost/time confirmation."""

from __future__ import annotations

from pathlib import Path

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Input

from ... import paths, samples, state
from ..fileutil import open_file
from ..modals import ChoiceModal, ConfirmModal
from .base import CapabilityScreen

CAPABILITY = "videos"

COST_WARNING = (
    "Video generation can take several minutes and bills real provider credits. Continue?"
)


class VideosScreen(CapabilityScreen):
    title_text = "Video generation"
    subtitle_text = "Blocking generate_video; the artifact is saved and opened."
    capability = CAPABILITY

    def compose_body(self) -> ComposeResult:
        yield Input(placeholder="Video prompt…", id="prompt")
        with Horizontal(classes="actions"):
            yield Button("Generate video", variant="primary", id="generate")
            yield Button("Sample prompt", id="sample")
            yield Button("Generate prompt", id="gen-prompt")

    def _generate(self, text: str) -> None:
        prompt = self.require_text(text, "a prompt")
        if prompt is None or not self.require_ready():
            return

        def confirmed(ok: bool) -> None:
            if ok:
                self._run(prompt)

        self.app.push_screen(ConfirmModal(COST_WARNING), confirmed)

    def _run(self, prompt: str) -> None:
        engine = state.current_engine(CAPABILITY)
        # Make sure a valid model is persisted before the factory reads the env,
        # so it does not fall back to the library's default (which may 404).
        state.ensure_supported_model(CAPABILITY)

        def call() -> str:
            from ai_api_unified import AIBaseVideoProperties, AIFactory

            client = AIFactory.get_ai_video_client()
            properties = AIBaseVideoProperties(
                output_dir=paths.VIDEOS_OUTPUT_DIR,
                timeout_seconds=1200,
                poll_interval_seconds=10,
            )
            result = client.generate_video(prompt, properties)
            lines = [
                f"Prompt:\n{escape(prompt)}\n",
                f"Job {escape(str(result.job.job_id))} status: {escape(str(result.job.status))}",
            ]
            for artifact in result.artifacts:
                if artifact.file_path:
                    open_file(Path(artifact.file_path))
                    lines.append(f"Artifact: {escape(str(artifact.file_path))}")
                elif artifact.remote_uri:
                    lines.append(f"Artifact (remote): {escape(artifact.remote_uri)}")
            return "\n".join(lines)

        self.run_blocking(call, description=f"Generating video via {engine} (blocking)")

    @on(Button.Pressed, "#generate")
    def _on_generate(self) -> None:
        self._generate(self.query_one("#prompt", Input).value)

    @on(Button.Pressed, "#gen-prompt")
    def _on_gen_prompt(self) -> None:
        def fill(text: str) -> None:
            self.query_one("#prompt", Input).value = text
            self.set_result(
                "result", f"Generated prompt (press Generate video to run it):\n\n{escape(text)}"
            )

        self.generate_prompt("video", fill)

    @on(Button.Pressed, "#sample")
    def _on_sample(self) -> None:
        options = [(text, text) for text in samples.VIDEO_GEN_PROMPTS]

        def chosen(prompt: str | None) -> None:
            if prompt:
                self.query_one("#prompt", Input).value = prompt
                self._generate(prompt)

        self.app.push_screen(ChoiceModal("Pick a prompt", options), chosen)

"""Step 5: the voice agent. LiveKit runs the loop; our ToolBox stays the brain."""
import asyncio
import json

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    cli,
    function_tool,
)
from livekit.plugins import mistralai

from .agent import SYSTEM_PROMPT
from .config import load_settings
from .menu_search import MenuSearch
from .store import OrderStore
from .order import Order
from .tools import MENU, ToolBox

STT_MODEL = "voxtral-mini-transcribe-realtime-3"
TTS_MODEL = "voxtral-mini-tts-3"
TTS_VOICE = "voice_447"          # American English; change if you prefer another
LLM_MODEL = "mistral-small-latest"


def context_bias_words() -> list[str]:
    """Every name + alias from the menu: STT gets told what to listen for.
    This is the kottu fix at the source (Voxtral context biasing)."""
    words: list[str] = []
    for item in MENU.values():
        for text in [item["name"]] + item.get("aliases", []):
            if text not in words:
                words.append(text)
    return words  # 30 items -> ~60 words, well under the 100 limit


def make_tools(box: ToolBox, slow_relay=None) -> list:
    """Build the LiveKit tools DIRECTLY from TOOL_REGISTRY via raw_schema:
    one schema, two runtimes, zero drift BY CONSTRUCTION. search_menu goes
    through a thread (the embedding call is network I/O; running it on the
    audio loop froze handling ~1s per search, seen in step 6 logs)."""
    from .tools import TOOL_REGISTRY

    def _build(reg: dict):
        schema = {"name": reg["name"], "description": reg["description"],
                  "parameters": reg["parameters"]}
        name = reg["name"]

        @function_tool(raw_schema=schema)
        async def _tool(context: RunContext, **kwargs) -> str:
            args = {k: v for k, v in kwargs.items() if v is not None}
            if name == "search_menu":
                return await asyncio.to_thread(box.execute, name, args)
            result = box.execute(name, args)
            if name == "note_frustration" and box.slow_mode and slow_relay is not None:
                # slow mode is CODE STATE: flip the live instructions too, so
                # pruning can never make the model forget rule 13.
                await slow_relay.engage()
            return result

        return _tool

    return [_build(reg) for reg in TOOL_REGISTRY]




class SlowModeRelay:
    """note_frustration -> agent.update_instructions(SYSTEM_PROMPT + MODE).
    Lives outside make_tools because Agent is constructed after its tools."""

    def __init__(self) -> None:
        self.agent = None
        self._engaged = False

    async def engage(self) -> None:
        if self.agent is None or self._engaged:
            return
        self._engaged = True
        from .agent import SYSTEM_PROMPT, SLOW_MODE_SUFFIX
        await self.agent.update_instructions(SYSTEM_PROMPT + SLOW_MODE_SUFFIX)


def warm_audio_resamplers() -> None:
    """Workaround for livekit/rust-sdks#1614: the soxr FFT cache inside
    livekit_ffi.dll initializes lazily WITHOUT a lock. If two resamplers are
    first-used at the same time (mic in + TTS out at session start), the
    half-initialized cache trips 'Assertion failed: FFT_LEN == -1' and Windows
    kills the whole process. Fix per the issue: force the cache init once,
    single-threaded, before any session audio flows."""
    import numpy as np
    from livekit import rtc

    for in_rate, out_rate in [(48000, 16000), (24000, 48000),
                              (44100, 24000), (48000, 24000)]:
        resampler = rtc.AudioResampler(in_rate, out_rate)
        silence = np.zeros(480, dtype=np.int16).tobytes()
        frame = rtc.AudioFrame(silence, in_rate, 1, 480)
        for _ in range(5):
            resampler.push(frame)


server = AgentServer()


@server.rtc_session(agent_name="order-taker")
async def entrypoint(ctx: JobContext) -> None:
    warm_audio_resamplers()   # run before ANY session audio can start
    settings = load_settings()
    order = Order()                         # one fresh order per caller
    store = OrderStore()                    # shared: persists orders + metrics
    box = ToolBox(order, MenuSearch(settings), store=store)

    slow_relay = SlowModeRelay()
    session = AgentSession(
        stt=mistralai.STT(
            model=STT_MODEL,
            language="en",
            context_bias=context_bias_words(),   # kottu, kiribath, coke...
        ),
        llm=mistralai.LLM(model=LLM_MODEL),
        tts=mistralai.TTS(model=TTS_MODEL, voice=TTS_VOICE, use_realtime=True),
    )
    agent = Agent(
        instructions=SYSTEM_PROMPT,
        tools=make_tools(box, slow_relay=slow_relay),
    )
    slow_relay.agent = agent   # note_frustration can now flip instructions live

    # -- Step 11: latency logging -------------------------------------------
    # Every metrics event LiveKit emits goes to SQLite. Off the audio loop
    # (thread) and failure-isolated: a metrics problem must never hurt a call.
    from livekit.agents.metrics import LLMMetrics, STTMetrics, TTSMetrics, EOUMetrics
    from datetime import datetime

    @session.on("metrics_collected")
    def _record(ev) -> None:
        try:
            m = ev.metrics
            now = datetime.now().isoformat(timespec="seconds")
            sess = ctx.job.id
            if isinstance(m, LLMMetrics):
                loop = asyncio.get_running_loop()
                loop.run_in_executor(None, lambda: store.record_metric(
                    "llm", now, sess, duration=m.duration, ttft=m.ttft,
                    cancelled=int(m.cancelled), prompt_tokens=m.prompt_tokens,
                    completion_tokens=m.completion_tokens))
            elif isinstance(m, TTSMetrics):
                loop = asyncio.get_running_loop()
                loop.run_in_executor(None, lambda: store.record_metric(
                    "tts", now, sess, duration=m.duration, ttfb=m.ttfb,
                    audio_duration=m.audio_duration,
                    cancelled=int(m.cancelled)))
            elif isinstance(m, STTMetrics):
                loop = asyncio.get_running_loop()
                loop.run_in_executor(None, lambda: store.record_metric(
                    "stt", now, sess, duration=m.duration,
                    audio_duration=m.audio_duration))
            elif isinstance(m, EOUMetrics):
                loop = asyncio.get_running_loop()
                loop.run_in_executor(None, lambda: store.record_metric(
                    "eou", now, sess,
                    end_of_utterance_delay=m.end_of_utterance_delay,
                    transcription_delay=m.transcription_delay))
        except Exception:   # noqa: BLE001 - metrics must never break a call
            pass

    await session.start(agent=agent, room=ctx.room)
    await session.generate_reply(
        instructions="Greet the caller warmly, one short sentence: welcome to "
                     "Spice Route Kitchen, what can I get you?")


if __name__ == "__main__":
    cli.run_app(server)

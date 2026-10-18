import asyncio
import re
import unicodedata
from collections import Counter


def strip_think_tag(text: str) -> str:
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()


def dominant_script(text: str) -> str:
    """The Unicode script most of the letters belong to, e.g. LATIN, CYRILLIC, CJK; "" without letters."""
    scripts = Counter(unicodedata.name(c, " ").split(" ")[0] for c in (text or "") if c.isalpha())
    return scripts.most_common(1)[0][0] if scripts else ""


RETRY_DELAYS = (2.0, 6.0, 15.0, 30.0)


async def retry_async(call, label: str, delays=RETRY_DELAYS):
    for attempt, delay in enumerate((*delays, None)):
        try:
            return await call()
        except Exception as e:
            if delay is None:
                print(f"[retry] {label} failed after {attempt + 1} attempts: {e!r}")
                return None
            print(f"[retry] {label} failed ({type(e).__name__}), retrying in {delay:.0f}s")
            await asyncio.sleep(delay)

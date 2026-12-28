import re
import numpy as np
import soundfile as sf
from kokoro import KPipeline

text = re.sub(r"\[[^\]]*\]", "", open("voice/script.txt", encoding="utf-8").read()).strip()
pipe = KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M")
for voice in ("hm_omega", "hm_psi"):
    audio = np.concatenate([np.asarray(a) for _, _, a in pipe(text, voice=voice, speed=1.0)])
    sf.write(f"voice/{voice}.wav", audio, 24000)

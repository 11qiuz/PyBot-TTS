"""Small interface to the same native renderer used by multilingual_s13 in WebUI."""
from __future__ import annotations

import hashlib
import re

import numpy as np


class Reader:
    def __init__(self):
        self.digest = self.profile = None

    def enroll(self, data):
        from exp_20_pybot_larynx.clone import decode_wav_bytes_to_24k_mono, extract_clone_profile
        from exp_20_pybot_larynx.clone.zh_p7_runtime import enroll_zh_p7_speaker

        digest = hashlib.sha256(data).hexdigest()
        if digest == self.digest:
            return self.profile
        if data[:4] != b'RIFF' or data[8:12] != b'WAVE':
            raise ValueError('请使用未压缩的 PCM WAV 文件。')
        y, info = decode_wav_bytes_to_24k_mono(data)
        if not 24000 <= len(y) <= 24000 * 30 or not np.isfinite(y).all():
            raise ValueError('请选 1 到 30 秒的人声 WAV。')
        if np.max(np.abs(y)) < 1e-4:
            raise ValueError('音量太小，请换一条清晰的录音。')
        profile = extract_clone_profile([y], name='参考声线', orig_sr_hint=info['orig_sr'])
        profile.p7_data = enroll_zh_p7_speaker([y], profile)
        if profile.p7_data is None:
            raise ValueError('无法提取 P8 建声参数，请换一段清晰的录音。')
        self.digest, self.profile = digest, profile
        return profile

    def render(self, text, key, seed, gap, reference=None):
        from exp_20_pybot_larynx.multilingual.renderer import synthesize_multilingual_native
        from pybot_webui.presets import VoiceParams

        if key == 'clone' and not reference:
            raise ValueError('请先选择本机的参考 WAV。')
        profile = self.enroll(reference) if key == 'clone' else None
        policy = {'female': 'sf', 'male': 'male', 'clone': 'auto'}[key]
        # A specified gap inserts exactly this much digital silence between
        # independently read clauses. Keep the stock phrasing in automatic mode.
        parts = [text] if gap is None else re.split(r'[，,。！？!?；;、…]+|\n+', text)
        parts = [s.strip() for s in parts if s.strip()]
        if not parts or (gap is not None and len(parts) < 2):
            raise ValueError('要指定停顿，请用逗号分开两段台词。')
        options = VoiceParams.from_dict(dict(seed=seed, engine_mode='multilingual_s13',
                                             auto_breath=False, clone_preset='p8_full'))
        audio, routes = [], []
        for phrase in parts:
            if not re.search(r'[\u3400-\u9fffA-Za-z0-9]', phrase):
                raise ValueError('请使用中文或英文台词。')
            y, _, meta = synthesize_multilingual_native(
                phrase, params=options, seed=seed, target_profile=profile,
                base_policy=policy, xling_clone=profile is not None,
                clone_preset='p8_full', clone_rate=False, clone_f0=True,
                clone_strength=options.imitation_strength, habit_strength=options.habit_imitation_strength,
                rms_target_db=-18.0)
            if profile is not None and meta.get('clone_stage') != 'p8' and re.fullmatch(
                    r'[\u3400-\u9fff\W]+', phrase):
                raise ValueError('这段未能启用 P8，请检查参考声音和台词。')
            if audio:
                audio.append(np.zeros(gap * 24))
            audio.append(y)
            routes.append(dict(base=meta.get('base_id'), stage=meta.get('clone_stage'),
                               preset=meta.get('clone_preset'), bank=meta.get('clone_bank')))
        engine = 'Native'
        if profile:
            active = {r['stage'] for r in routes}
            engine = {'p8': 'P8', 'p8_xling_bridge': 'P8 bridge', 'legacy': 'Legacy'}.get(
                next(iter(active)), 'Clone') if len(active) == 1 else 'Mixed'
        return np.concatenate(audio), dict(engine=engine, speaker=key, routes=routes)

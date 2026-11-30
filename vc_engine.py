#!/usr/bin/env python3
"""
vc_engine.py — Универсальный движок для конвертации голоса.

Поддерживает:
  - 'v2' / 'v2.0': Seed-VC v2 (hubert-bsqvae, 22.05 kHz, AR + CFM)
  - 'v1-svc' / 'svc': Seed-VC v1.0 Singing Voice Conversion (Whisper-base + F0, 44.1 kHz)
  - 'v1-vc' / 'vc': Seed-VC v1.0 Voice Conversion (Whisper-small, 22.05 kHz)
  - 'rvc': RVC (Retrieval-based Voice Conversion) через обученный .pth чекпоинт

Автоматически загружает нужную архитектуру и чекпоинты один раз,
предоставляя унифицированный метод `convert(...)`.
"""

import os
import sys
import time
import traceback
import torch

# Совместимость с PyTorch 2.6+ (где weights_only=True по умолчанию ломает fairseq и hubert)
try:
    import fairseq.data.dictionary
    if hasattr(torch.serialization, 'add_safe_globals'):
        torch.serialization.add_safe_globals([fairseq.data.dictionary.Dictionary])
except Exception:
    pass

_orig_torch_load = torch.load
def _compat_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _compat_torch_load

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SEED_VC_DIR = os.path.join(THIS_DIR, 'models', 'seed-vc')
RVC_DIR = os.path.join(THIS_DIR, 'models', 'RVC')


def detect_device():
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        print(f"[DEVICE] CUDA обнаружен: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        dev = torch.device('mps')
        print("[DEVICE] Apple MPS обнаружен")
    else:
        dev = torch.device('cpu')
        print("[DEVICE] CUDA не найдена — используется CPU")
    return dev


def normalize_model_version(ver: str) -> str:
    ver_clean = ver.lower().strip().replace('_', '-').replace('.0', '')
    if ver_clean in ('v2', 'v2-vc', 'v2-hubert'):
        return 'v2'
    if ver_clean in ('v1-svc', 'svc', 'singing', 'v1-singing', '44k'):
        return 'v1-svc'
    if ver_clean in ('v1-vc', 'vc', 'v1', 'speech', 'v1-speech', '22k'):
        return 'v1-vc'
    if ver_clean in ('rvc', 'rvc-v1', 'rvc-v2', 'retrieval'):
        return 'rvc'
    raise ValueError(f"Неизвестная версия модели '{ver}'. Допустимые: 'v2', 'v1-svc', 'v1-vc', 'rvc'")


class VoiceConverter:
    def __init__(self, model_version='v2', device=None, args=None):
        self.model_version = normalize_model_version(model_version)
        self.device = device or detect_device()
        self.args = args or object()
        self.dtype = torch.float16 if self.device.type in ('cuda', 'mps') else torch.float32

        if self.model_version == 'rvc':
            # RVC не использует seed-vc директорию
            self._init_rvc(args)
            return

        # Переходим в директорию seed-vc для корректного импорта внутренних зависимостей
        orig_dir = os.getcwd()
        if not os.path.isdir(SEED_VC_DIR):
            raise FileNotFoundError(f"Не найдена директория seed-vc: {SEED_VC_DIR}")

        os.chdir(SEED_VC_DIR)
        if SEED_VC_DIR not in sys.path:
            sys.path.insert(0, SEED_VC_DIR)

        try:
            if self.model_version == 'v2':
                self._init_v2(args)
            elif self.model_version in ('v1-svc', 'v1-vc'):
                self._init_v1(args)
        finally:
            os.chdir(orig_dir)

    # ────────────────────────────────────────────────────────
    # Инициализация Seed-VC v2
    # ────────────────────────────────────────────────────────
    def _init_v2(self, args):
        print(f"[INIT] Загрузка Seed-VC v2 (hubert-bsqvae, 22.05 kHz)...")
        import yaml
        from hydra.utils import instantiate
        from omegaconf import DictConfig

        cfg_path = os.path.join(SEED_VC_DIR, 'configs', 'v2', 'vc_wrapper.yaml')
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"Конфиг v2 не найден: {cfg_path}")

        cfg = DictConfig(yaml.safe_load(open(cfg_path, 'r')))
        self.vc_wrapper = instantiate(cfg)

        ar_ckpt = getattr(args, 'ar_checkpoint', None)
        cfm_ckpt = getattr(args, 'cfm_checkpoint', None)
        self.vc_wrapper.load_checkpoints(
            ar_checkpoint_path=ar_ckpt,
            cfm_checkpoint_path=cfm_ckpt,
        )
        self.vc_wrapper.to(self.device)
        self.vc_wrapper.eval()
        self.vc_wrapper.setup_ar_caches(
            max_batch_size=1, max_seq_len=4096, dtype=self.dtype, device=self.device
        )
        print("[INFO] Seed-VC v2 успешно инициализирован.")

    # ────────────────────────────────────────────────────────
    # Инициализация Seed-VC v1 (SVC или VC)
    # ────────────────────────────────────────────────────────
    def _init_v1(self, args):
        is_svc = (self.model_version == 'v1-svc')
        arg_f0 = getattr(args, 'f0_condition', None)
        self.f0_condition = is_svc if arg_f0 is None else bool(arg_f0)
        self.fp16 = (self.device.type in ('cuda', 'mps')) and getattr(args, 'fp16', True)

        desc = "Singing Voice Conversion (44.1 kHz + F0)" if self.f0_condition else "Voice Conversion (22.05 kHz)"
        print(f"[INIT] Загрузка Seed-VC v1: {desc}...")

        import yaml
        from hf_utils import load_custom_model_from_hf
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from modules.campplus.DTDNN import CAMPPlus

        custom_ckpt = getattr(args, 'checkpoint', None)
        custom_cfg = getattr(args, 'config', None)

        if not self.f0_condition:
            if custom_ckpt is None:
                dit_checkpoint_path, dit_config_path = load_custom_model_from_hf(
                    "Plachta/Seed-VC",
                    "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
                    "config_dit_mel_seed_uvit_whisper_small_wavenet.yml"
                )
            else:
                dit_checkpoint_path, dit_config_path = custom_ckpt, custom_cfg
            self.f0_fn = None
        else:
            if custom_ckpt is None:
                dit_checkpoint_path, dit_config_path = load_custom_model_from_hf(
                    "Plachta/Seed-VC",
                    "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
                    "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
                )
            else:
                dit_checkpoint_path, dit_config_path = custom_ckpt, custom_cfg

            from modules.rmvpe import RMVPE
            rmvpe_path = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
            f0_extractor = RMVPE(rmvpe_path, is_half=False, device=self.device)
            self.f0_fn = f0_extractor.infer_from_audio

        config = yaml.safe_load(open(dit_config_path, "r"))
        model_params = recursive_munch(config["model_params"])
        model_params.dit_type = 'DiT'
        model = build_model(model_params, stage="DiT")
        self.hop_length = config["preprocess_params"]["spect_params"]["hop_length"]
        self.sr = config["preprocess_params"]["sr"]

        model, _, _, _ = load_checkpoint(
            model, None, dit_checkpoint_path,
            load_only_params=True, ignore_modules=[], is_distributed=False,
        )
        for key in model:
            model[key].eval()
            model[key].to(self.device)
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
        self.model_v1 = model

        # CAMPPlus
        campplus_ckpt_path = load_custom_model_from_hf(
            "funasr/campplus", "campplus_cn_common.bin", config_filename=None
        )
        campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
        campplus_model.eval()
        campplus_model.to(self.device)
        self.campplus_model = campplus_model

        # Вокодер
        vocoder_type = model_params.vocoder.type
        if vocoder_type == 'bigvgan':
            from modules.bigvgan import bigvgan
            bigvgan_name = model_params.vocoder.name
            bigvgan_model = bigvgan.BigVGAN.from_pretrained(bigvgan_name, use_cuda_kernel=False)
            bigvgan_model.remove_weight_norm()
            bigvgan_model = bigvgan_model.eval().to(self.device)
            self.vocoder_fn = bigvgan_model
        else:
            raise NotImplementedError(f"Vocoder {vocoder_type} не поддерживается в автоматическом режиме")

        # Speech tokenizer
        speech_tokenizer_type = model_params.speech_tokenizer.type
        if speech_tokenizer_type == 'whisper':
            from transformers import AutoFeatureExtractor, WhisperModel
            whisper_name = model_params.speech_tokenizer.name
            whisper_model = WhisperModel.from_pretrained(
                whisper_name, torch_dtype=torch.float16 if self.fp16 else torch.float32
            ).to(self.device)
            del whisper_model.decoder
            whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_name)

            def semantic_fn(waves_16k):
                ori_inputs = whisper_feature_extractor(
                    [waves_16k.squeeze(0).cpu().numpy()],
                    return_tensors="pt",
                    return_attention_mask=True
                )
                ori_input_features = whisper_model._mask_input_features(
                    ori_inputs.input_features, attention_mask=ori_inputs.attention_mask
                ).to(self.device)
                with torch.no_grad():
                    ori_outputs = whisper_model.encoder(
                        ori_input_features.to(whisper_model.encoder.dtype),
                        head_mask=None,
                        output_attentions=False,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                S_ori = ori_outputs.last_hidden_state.to(torch.float32)
                S_ori = S_ori[:, :waves_16k.size(-1) // 320 + 1]
                return S_ori

            self.semantic_fn = semantic_fn
        else:
            raise NotImplementedError(f"Tokenizer {speech_tokenizer_type} не поддерживается")

        # Mel spectrogram function
        from modules.audio import mel_spectrogram
        mel_fn_args = {
            "n_fft": config['preprocess_params']['spect_params']['n_fft'],
            "win_size": config['preprocess_params']['spect_params']['win_length'],
            "hop_size": config['preprocess_params']['spect_params']['hop_length'],
            "num_mels": config['preprocess_params']['spect_params']['n_mels'],
            "sampling_rate": self.sr,
            "fmin": config['preprocess_params']['spect_params'].get('fmin', 0),
            "fmax": None if config['preprocess_params']['spect_params'].get('fmax', "None") == "None" else 8000,
            "center": False
        }
        self.to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)
        print(f"[INFO] Seed-VC v1 ({desc}) успешно инициализирован.")

    # ────────────────────────────────────────────────────────
    # Инициализация RVC
    # ────────────────────────────────────────────────────────
    def _init_rvc(self, args):
        """
        Загружает RVC-модель (Retrieval-based Voice Conversion).

        Аргументы args:
          - rvc_model_path (str)       : путь к .pth чекпоинту (обязательно)
          - rvc_index_path (str|None)  : путь к .index FAISS-файлу (опционально)
          - hubert_path    (str|None)  : путь к hubert_base.pt
                                         (если None — ищется в моделях RVC)
        """
        pth_path = getattr(args, 'rvc_model_path', None)
        if not pth_path or not os.path.isfile(pth_path):
            raise FileNotFoundError(
                f"[RVC] Чекпоинт не найден: '{pth_path}'. "
                "Укажите --rvc-model-path /path/to/Model.pth"
            )

        self.rvc_index_path = getattr(args, 'rvc_index_path', None) or ''
        if self.rvc_index_path and not os.path.isfile(self.rvc_index_path):
            print(f"[RVC] WARN: index-файл не найден '{self.rvc_index_path}', будет использован без индекса")
            self.rvc_index_path = ''

        # Определяем путь к hubert_base.pt
        hubert_path = getattr(args, 'hubert_path', None)
        if not hubert_path:
            candidates = [
                os.path.join(RVC_DIR, 'hubert_base.pt'),
                os.path.join(THIS_DIR, 'models', 'hubert_base.pt'),
                os.path.join(os.path.expanduser('~'), '.cache', 'rvc', 'hubert_base.pt'),
            ]
            for c in candidates:
                if os.path.isfile(c):
                    hubert_path = c
                    break

        # Если не найден локально — пробуем скачать через huggingface_hub
        if not hubert_path or not os.path.isfile(hubert_path):
            try:
                from huggingface_hub import hf_hub_download
                print("[RVC] Скачивание hubert_base.pt с HuggingFace (lj1995/VoiceConversionWebUI)...")
                hubert_path = hf_hub_download(
                    repo_id="lj1995/VoiceConversionWebUI",
                    filename="hubert_base.pt",
                    cache_dir=os.path.join(SEED_VC_DIR, "checkpoints")
                )
            except Exception as e:
                print(f"[RVC] Не удалось автоматически скачать hubert_base.pt: {e}")

        if not hubert_path or not os.path.isfile(hubert_path):
            raise FileNotFoundError(
                "[RVC] hubert_base.pt не найден. Скачайте: "
                "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt "
                f"и положите в {os.path.join(RVC_DIR, 'hubert_base.pt')} "
                "или укажите --hubert-path."
            )
        self.rvc_hubert_path = hubert_path

        # Добавляем родительскую директорию RVC в sys.path чтобы `import rvc` работало
        rvc_parent = os.path.dirname(RVC_DIR)
        if rvc_parent not in sys.path:
            sys.path.insert(0, rvc_parent)

        # RVC ожидает переменные окружения для путей по умолчанию (index_root, weight_root, hubert_path и т.д.)
        pth_dir = os.path.dirname(os.path.abspath(pth_path))
        os.environ.setdefault("index_root", os.path.dirname(os.path.abspath(self.rvc_index_path)) if self.rvc_index_path else pth_dir)
        os.environ.setdefault("weight_root", pth_dir)
        os.environ.setdefault("hubert_path", self.rvc_hubert_path)

        print(f"[INIT] Загрузка RVC: {os.path.basename(pth_path)}...")

        # Config — singleton с argparse; создаём вручную без парсинга argv
        import json
        from rvc.configs.config import Config

        # Принудительно сбрасываем singleton (нужен для интеграции вне CLI)
        if hasattr(Config, '_instance'):
            del Config._instance

        cfg = Config.__new__(Config)
        cfg.device = str(self.device)
        cfg.is_half = self.device.type in ('cuda', 'mps')
        cfg.use_jit = False
        cfg.n_cpu = os.cpu_count() or 4
        cfg.gpu_name = None
        cfg.gpu_mem = None
        cfg.instead = str(self.device)
        cfg.dml = False
        cfg.listen_port = 7865
        cfg.python_cmd = sys.executable
        cfg.noparallel = False
        cfg.noautoopen = False

        # Загружаем JSON-конфиги вручную (чтобы не вызывать argparse)
        rvc_cfg_dir = os.path.join(RVC_DIR, 'configs')
        cfg.json_config = {}
        for root, _, files in os.walk(rvc_cfg_dir):
            for f in files:
                if f.endswith('.json'):
                    fp = os.path.join(root, f)
                    with open(fp, 'r') as fh:
                        cfg.json_config[fp] = json.load(fh)

        # Параметры сегментации аудио
        if cfg.is_half:
            cfg.x_pad, cfg.x_query, cfg.x_center, cfg.x_max = 3, 10, 60, 65
        else:
            cfg.x_pad, cfg.x_query, cfg.x_center, cfg.x_max = 1, 6, 38, 41

        # Регистрируем как singleton
        Config._instance = cfg
        self._rvc_config = cfg

        from rvc.modules.vc.modules import VC
        self._rvc_vc = VC()
        self._rvc_vc.get_vc(pth_path)

        print(f"[INFO] RVC успешно инициализирован. "
              f"tgt_sr={self._rvc_vc.tgt_sr}, "
              f"rvc_version={self._rvc_vc.version}, "
              f"f0={self._rvc_vc.if_f0}")

    # ────────────────────────────────────────────────────────
    # Общий вызов конвертации
    # ────────────────────────────────────────────────────────
    def convert_file(self, source_path: str, reference_path: str, output_path: str, params: dict):
        """
        Конвертирует один файл и сохраняет результат в output_path.
        Возвращает: (success: bool, error_message: str | None)
        """
        if self.model_version == 'rvc':
            return self._convert_rvc(source_path, output_path, params)

        orig_dir = os.getcwd()
        os.chdir(SEED_VC_DIR)
        try:
            if self.model_version == 'v2':
                return self._convert_v2(source_path, reference_path, output_path, params)
            else:
                return self._convert_v1(source_path, reference_path, output_path, params)
        except Exception as e:
            return False, traceback.format_exc()
        finally:
            os.chdir(orig_dir)

    def _convert_rvc(self, source_path: str, output_path: str, params: dict):
        """
        Конвертация через RVC (reference_path игнорируется — тембр задан обученным .pth).

        Параметры из params:
          - f0_up_key      (int)   : транспозиция в полутонах [default: 0]
          - f0_method      (str)   : алгоритм pitch-трекинга: rmvpe|harvest|pm|crepe [default: rmvpe]
          - index_rate     (float) : вес FAISS-поиска 0.0–1.0 [default: 0.75]
          - filter_radius  (int)   : радиус медианного фильтра F0 [default: 3]
          - resample_sr    (int)   : ресемплинг выхода (0 = не менять) [default: 0]
          - rms_mix_rate   (float) : смешение огибающей громкости [default: 0.25]
          - protect        (float) : защита глухих согласных [default: 0.33]
        """
        import librosa
        import soundfile as sf
        import numpy as np

        f0_up_key    = int(params.get('f0_up_key', params.get('semi_tone_shift', 0)))
        f0_method    = params.get('f0_method', 'rmvpe')
        index_rate   = float(params.get('index_rate', 0.75))
        filter_radius = int(params.get('filter_radius', 3))
        resample_sr  = int(params.get('resample_sr', 0))
        rms_mix_rate = float(params.get('rms_mix_rate', 0.25))
        protect      = float(params.get('protect', 0.33))

        # При использовании rmvpe нужен rmvpe_root в переменных окружения
        if f0_method == 'rmvpe':
            rmvpe_pt = os.path.join(RVC_DIR, 'rmvpe.pt')
            if not os.path.isfile(rmvpe_pt):
                # Проверяем модели VocaAI
                vocabase_rmvpe = os.path.join(THIS_DIR, 'models', 'RMVPE', 'weights', 'rmvpe.pt')
                if os.path.isfile(vocabase_rmvpe):
                    rmvpe_pt = vocabase_rmvpe
                else:
                    # Fallback: попробуем найти в кэше
                    from pathlib import Path
                    hf_cache = Path.home() / '.cache' / 'huggingface' / 'hub'
                    found = list(hf_cache.rglob('rmvpe.pt')) if hf_cache.exists() else []
                    if not found:
                        found = list(Path(SEED_VC_DIR).rglob('rmvpe.pt'))
                    if found:
                        rmvpe_pt = str(found[0])
                    else:
                        print("[RVC] WARN: rmvpe.pt не найден, переключаемся на harvest")
                        f0_method = 'harvest'
            if f0_method == 'rmvpe':
                os.environ['rmvpe_root'] = os.path.dirname(rmvpe_pt)

        try:
            # В rvc метод инференса называется vc_single (в старых форках VoiceConversionWebUI был vc_inference)
            infer_fn = getattr(self._rvc_vc, 'vc_single', None) or getattr(self._rvc_vc, 'vc_inference', None)
            if infer_fn is None:
                raise AttributeError("В классе VC не найден метод vc_single или vc_inference")

            tgt_sr, audio_opt, times, err = infer_fn(
                sid=0,
                input_audio_path=source_path,
                f0_up_key=f0_up_key,
                f0_method=f0_method,
                f0_file=None,
                index_file=self.rvc_index_path if self.rvc_index_path else None,
                index_rate=index_rate,
                filter_radius=filter_radius,
                resample_sr=resample_sr,
                rms_mix_rate=rms_mix_rate,
                protect=protect,
                hubert_path=self.rvc_hubert_path,
            )

            if err is not None:
                return False, str(err)
            if audio_opt is None:
                return False, "RVC вернула пустой результат"

            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

            # RVC возвращает audio_opt в формате int16 ([-32768, 32767]).
            # Приводим к float32 [-1.0, 1.0] для корректной обработки soundfile и librosa
            if audio_opt.dtype == np.int16:
                audio_opt = audio_opt.astype(np.float32) / 32768.0
            elif audio_opt.dtype != np.float32:
                audio_opt = audio_opt.astype(np.float32)
                max_val = np.abs(audio_opt).max()
                if max_val > 1.0:
                    audio_opt /= max_val

            # Ресемплинг до 44100 Hz (стандарт UTAU)
            out_sr = tgt_sr
            if out_sr != 44100:
                audio_opt = librosa.resample(
                    audio_opt, orig_sr=out_sr, target_sr=44100
                )
                out_sr = 44100

            # Пиковая нормализация с запасом (headroom -0.5 dB) для предотвращения любого клиппинга
            peak = np.abs(audio_opt).max()
            if peak > 0.95:
                audio_opt = audio_opt * (0.95 / peak)

            sf.write(output_path, audio_opt, out_sr, subtype='PCM_16')
            return True, None

        except Exception:
            return False, traceback.format_exc()

    def _convert_v2(self, source_path, reference_path, output_path, params):
        import soundfile as sf
        generator = self.vc_wrapper.convert_voice_with_streaming(
            source_audio_path=source_path,
            target_audio_path=reference_path,
            diffusion_steps=params.get('diffusion_steps', 30),
            length_adjust=params.get('length_adjust', 1.0),
            intelligebility_cfg_rate=params.get('intelligibility_cfg_rate', 0.7),
            similarity_cfg_rate=params.get('similarity_cfg_rate', 0.7),
            top_p=params.get('top_p', 0.9),
            temperature=params.get('temperature', 1.0),
            repetition_penalty=params.get('repetition_penalty', 1.0),
            convert_style=params.get('convert_style', False),
            anonymization_only=False,
            device=self.device,
            dtype=self.dtype,
            stream_output=True,
        )

        full_audio = None
        for _, full_audio in generator:
            pass

        if full_audio is None:
            return False, "V2 не вернула аудио"

        save_sr, audio_data = full_audio
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sf.write(output_path, audio_data, save_sr)
        return True, None

    def _convert_v1(self, source_path, reference_path, output_path, params):
        import numpy as np
        import librosa
        import torchaudio
        import soundfile as sf

        sr = self.sr
        hop_length = self.hop_length
        max_context_window = sr // hop_length * 30
        overlap_frame_len = 16
        overlap_wave_len = overlap_frame_len * hop_length

        diffusion_steps = params.get('diffusion_steps', 30)
        length_adjust = params.get('length_adjust', 1.0)
        inference_cfg_rate = params.get('inference_cfg_rate', params.get('similarity_cfg_rate', 0.7))
        auto_f0_adjust = params.get('auto_f0_adjust', False)
        pitch_shift = params.get('semi_tone_shift', 0)

        with torch.no_grad():
            source_audio = librosa.load(source_path, sr=sr)[0]
            ref_audio = librosa.load(reference_path, sr=sr)[0]

            source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(self.device)
            ref_audio = torch.tensor(ref_audio[:sr * 25]).unsqueeze(0).float().to(self.device)

            converted_waves_16k = torchaudio.functional.resample(source_audio, sr, 16000)
            if converted_waves_16k.size(-1) <= 16000 * 30:
                S_alt = self.semantic_fn(converted_waves_16k)
            else:
                overlapping_time = 5
                S_alt_list = []
                buffer = None
                traversed_time = 0
                while traversed_time < converted_waves_16k.size(-1):
                    if buffer is None:
                        chunk = converted_waves_16k[:, traversed_time:traversed_time + 16000 * 30]
                    else:
                        chunk = torch.cat(
                            [buffer, converted_waves_16k[:, traversed_time:traversed_time + 16000 * (30 - overlapping_time)]],
                            dim=-1)
                    S_alt = self.semantic_fn(chunk)
                    if traversed_time == 0:
                        S_alt_list.append(S_alt)
                    else:
                        S_alt_list.append(S_alt[:, 50 * overlapping_time:])
                    buffer = chunk[:, -16000 * overlapping_time:]
                    traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - 16000 * overlapping_time
                S_alt = torch.cat(S_alt_list, dim=1)

            ori_waves_16k = torchaudio.functional.resample(ref_audio, sr, 16000)
            S_ori = self.semantic_fn(ori_waves_16k)

            mel = self.to_mel(source_audio.to(self.device).float())
            mel2 = self.to_mel(ref_audio.to(self.device).float())

            target_lengths = torch.LongTensor([int(mel.size(2) * length_adjust)]).to(mel.device)
            target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)

            feat2 = torchaudio.compliance.kaldi.fbank(
                ori_waves_16k, num_mel_bins=80, dither=0, sample_frequency=16000
            )
            feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
            style2 = self.campplus_model(feat2.unsqueeze(0))

            if self.f0_condition:
                F0_ori = self.f0_fn(ori_waves_16k[0], thred=0.03)
                F0_alt = self.f0_fn(converted_waves_16k[0], thred=0.03)

                F0_ori = torch.from_numpy(F0_ori).to(self.device)[None]
                F0_alt = torch.from_numpy(F0_alt).to(self.device)[None]

                voiced_F0_ori = F0_ori[F0_ori > 1]
                voiced_F0_alt = F0_alt[F0_alt > 1]

                log_f0_alt = torch.log(F0_alt + 1e-5)
                voiced_log_f0_ori = torch.log(voiced_F0_ori + 1e-5)
                voiced_log_f0_alt = torch.log(voiced_F0_alt + 1e-5)
                median_log_f0_ori = torch.median(voiced_log_f0_ori) if len(voiced_log_f0_ori) > 0 else 0
                median_log_f0_alt = torch.median(voiced_log_f0_alt) if len(voiced_log_f0_alt) > 0 else 0

                shifted_log_f0_alt = log_f0_alt.clone()
                if auto_f0_adjust and len(voiced_log_f0_ori) > 0 and len(voiced_log_f0_alt) > 0:
                    shifted_log_f0_alt[F0_alt > 1] = log_f0_alt[F0_alt > 1] - median_log_f0_alt + median_log_f0_ori
                shifted_f0_alt = torch.exp(shifted_log_f0_alt)
                if pitch_shift != 0:
                    shifted_f0_alt[F0_alt > 1] = shifted_f0_alt[F0_alt > 1] * (2 ** (pitch_shift / 12))
            else:
                F0_ori = None
                shifted_f0_alt = None

            cond, _, _, _, _ = self.model_v1.length_regulator(
                S_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0_alt
            )
            prompt_condition, _, _, _, _ = self.model_v1.length_regulator(
                S_ori, ylens=target2_lengths, n_quantizers=3, f0=F0_ori
            )

            max_source_window = max_context_window - mel2.size(2)
            processed_frames = 0
            generated_wave_chunks = []

            def crossfade_fn(c1, c2, ovlp):
                fade_out = np.cos(np.linspace(0, np.pi / 2, ovlp)) ** 2
                fade_in = np.cos(np.linspace(np.pi / 2, 0, ovlp)) ** 2
                if len(c2) < ovlp:
                    c2[:ovlp] = c2[:ovlp] * fade_in[:len(c2)] + (c1[-ovlp:] * fade_out)[:len(c2)]
                else:
                    c2[:ovlp] = c2[:ovlp] * fade_in + c1[-ovlp:] * fade_out
                return c2

            use_autocast = (self.device.type in ('cuda', 'mps'))
            autocast_ctx = torch.autocast(device_type=self.device.type, dtype=torch.float16) if use_autocast else torch.no_grad()

            while processed_frames < cond.size(1):
                chunk_cond = cond[:, processed_frames:processed_frames + max_source_window]
                is_last_chunk = (processed_frames + max_source_window >= cond.size(1))
                cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)
                
                with autocast_ctx:
                    vc_target = self.model_v1.cfm.inference(
                        cat_condition,
                        torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
                        mel2, style2, None, diffusion_steps,
                        inference_cfg_rate=inference_cfg_rate
                    )
                    vc_target = vc_target[:, :, mel2.size(-1):]

                vc_target_clean = vc_target.detach().clone().float()
                vc_wave = self.vocoder_fn(vc_target_clean).squeeze()
                if vc_wave.ndim == 1:
                    vc_wave = vc_wave[None, :]

                if processed_frames == 0:
                    if is_last_chunk:
                        generated_wave_chunks.append(vc_wave[0].cpu().numpy())
                        break
                    generated_wave_chunks.append(vc_wave[0, :-overlap_wave_len].cpu().numpy())
                    previous_chunk = vc_wave[0, -overlap_wave_len:]
                    processed_frames += vc_target.size(2) - overlap_frame_len
                elif is_last_chunk:
                    output_wave = crossfade_fn(previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len)
                    generated_wave_chunks.append(output_wave)
                    processed_frames += vc_target.size(2) - overlap_frame_len
                    break
                else:
                    output_wave = crossfade_fn(previous_chunk.cpu().numpy(), vc_wave[0, :-overlap_wave_len].cpu().numpy(), overlap_wave_len)
                    generated_wave_chunks.append(output_wave)
                    previous_chunk = vc_wave[0, -overlap_wave_len:]
                    processed_frames += vc_target.size(2) - overlap_frame_len

            out_wave = np.concatenate(generated_wave_chunks)
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            sf.write(output_path, out_wave, sr)
            return True, None

# ==============================================================================
# Generate SSL Features (Direct) — 支持 Wav2Vec2 / Whisper / HuBERT
#
# 直接使用冻结的预训练模型提取 encoder 最后一层隐状态 [1, T, D]，
# 不做任何微调，保留完整时间维度（MOSA-Net+ 风格）。
# ==============================================================================

import os
import argparse
import torch
import numpy as np
import torchaudio
from tqdm import tqdm


def Get_filenames(ListPath):
    FileList = []
    with open(ListPath) as fp:
        for line in fp:
            FileList.append(line.strip("\n"))
    return FileList


def load_model_and_processor(pretrained_model_path, model_type, device):
    """
    根据 model_type 加载对应的预训练模型和处理器。

    返回: (model, processor_or_feature_extractor, model_type)
    """
    if model_type == 'whisper':
        from transformers import AutoFeatureExtractor, WhisperModel
        model = WhisperModel.from_pretrained(pretrained_model_path, torch_dtype=torch.float32).to(device)
        feature_extractor = AutoFeatureExtractor.from_pretrained(pretrained_model_path)
        return model, feature_extractor

    elif model_type == 'wav2vec2':
        from transformers import AutoFeatureExtractor, Wav2Vec2Model
        model = Wav2Vec2Model.from_pretrained(pretrained_model_path, torch_dtype=torch.float32).to(device)
        feature_extractor = AutoFeatureExtractor.from_pretrained(pretrained_model_path)
        return model, feature_extractor

    elif model_type == 'hubert':
        from transformers import AutoFeatureExtractor, HubertModel
        model = HubertModel.from_pretrained(pretrained_model_path, torch_dtype=torch.float32).to(device)
        feature_extractor = AutoFeatureExtractor.from_pretrained(pretrained_model_path)
        return model, feature_extractor

    else:
        raise ValueError(f"不支持的模型类型: {model_type}，请选择 whisper / wav2vec2 / hubert")


def extract_whisper(model, feature_extractor, wavefile, device):
    """
    Whisper 特征提取（短音频加速版）：
    - feature_extractor 用 padding=False，不再把 mel pad 到 30s，直接按实际音频长度算 mel。
    - 手动跑 encoder forward：conv1 → conv2 → 切片 embed_positions → encoder 层。
      （新版 transformers 的 WhisperEncoder.forward 会硬性校验 mel_len==3000，所以不能直接调。）
    - 输出帧数严格 = ⌈samples/320⌉，与 wav2vec2/hubert 50 Hz 时间分辨率对齐。
    - 长于 30s 的音频按 30s 安全截断（mel 截到 3000，对应 1500 encoder 帧）。
    返回: [1, T_real, D] numpy array
    """
    wav, sr = _load_wav_mono(wavefile)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, 16000).squeeze(0)
    audio = wav.numpy()
    audio_samples = audio.shape[0]

    # 关键：padding=False 让 mel 长度 = 实际音频长度，避免 30s padding 的浪费
    inputs = feature_extractor(
        audio, sampling_rate=16000, return_tensors="pt", padding=False
    )
    input_features = inputs.input_features.to(device)  # [1, n_mel, mel_len]

    encoder = model.encoder
    max_mel = encoder.embed_positions.weight.shape[0] * 2  # 1500 * 2 = 3000
    if input_features.shape[-1] > max_mel:
        input_features = input_features[..., :max_mel]

    # 手动 encoder forward（绕开 mel_len==3000 的硬性校验）
    inputs_embeds = torch.nn.functional.gelu(encoder.conv1(input_features))
    inputs_embeds = torch.nn.functional.gelu(encoder.conv2(inputs_embeds))
    inputs_embeds = inputs_embeds.permute(0, 2, 1)  # [1, T, D]

    embed_pos = encoder.embed_positions.weight[: inputs_embeds.shape[1]]
    hidden_states = inputs_embeds + embed_pos

    for encoder_layer in encoder.layers:
        hidden_states = encoder_layer(
            hidden_states, attention_mask=None, layer_head_mask=None
        )[0]
    hidden_states = encoder.layer_norm(hidden_states)

    feat = hidden_states.detach().cpu().numpy()  # [1, T, D]

    # 与 wav2vec2/hubert 对齐：输出帧数严格 = ⌈samples/320⌉
    real_frames = int(np.ceil(audio_samples / 320))
    real_frames = min(real_frames, feat.shape[1])
    feat = feat[:, :real_frames, :]
    return feat


def _load_wav_mono(wavefile):
    """读取 wav -> [T] float32 torch tensor + 采样率 (优先 soundfile, 退回 torchaudio)。"""
    try:
        import soundfile as sf
        wav_np, sr = sf.read(wavefile, dtype='float32', always_2d=False)
        if wav_np.ndim == 2:
            wav_np = wav_np.mean(axis=1)
        wav = torch.from_numpy(wav_np)
    except ImportError:
        wav, sr = torchaudio.load(wavefile)
        wav = wav.mean(dim=0) if wav.ndim == 2 else wav.squeeze(0)
    return wav, sr


def extract_wav2vec2_or_hubert(model, processor, wavefile, device):
    """
    Wav2Vec2 / HuBERT 特征提取：使用 processor 处理音频 → encoder。
    返回: [1, T, D] numpy array
    """
    wav, sr = _load_wav_mono(wavefile)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, 16000).squeeze(0)

    inputs = processor(
        wav.numpy(), sampling_rate=16000, return_tensors="pt", padding=True
    )
    input_values = inputs["input_values"].to(device)
    attention_mask = inputs.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    with torch.no_grad():
        res = model(input_values, attention_mask=attention_mask, return_dict=True)
    last_hidden_state = res.last_hidden_state  # [1, T, D]
    feat = last_hidden_state.detach().cpu().numpy()
    return feat


def extract(input_list, filename, directory, mode, model_type, pretrained_model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DEVICE: {device}")
    print(f"模型类型: {model_type}")
    print(f"预训练模型路径: {pretrained_model_path}")

    model, processor = load_model_and_processor(pretrained_model_path, model_type, device)
    model.eval()

    list_new = []
    for i in tqdm(range(len(input_list)), desc="Extracting"):

        line = input_list[i].strip()
        parts = [p.strip() for p in line.split(',') if p.strip()]
        if len(parts) <= 1:
            parts = line.split()
        if len(parts) == 1:
            wavefile = parts[0]
        else:
            wavefile = next(
                (p for p in parts if p.lower().endswith('.wav') or '/' in p),
                parts[-1],
            )

        wave_name = os.path.basename(wavefile)
        name = os.path.splitext(wave_name)[0]
        new_name = name + '.npy'
        cached_path = os.path.join(directory, new_name)

        with torch.no_grad():
            if model_type == 'whisper':
                feat = extract_whisper(model, processor, wavefile, device)
            else:
                feat = extract_wav2vec2_or_hubert(model, processor, wavefile, device)

        np.save(cached_path, feat)
        info = str(cached_path)
        list_new.append(info)

    with open(filename + '.txt', 'w') as g:
        for item in list_new:
            g.write("%s\n" % item)

    # 打印特征信息
    sample_feat = np.load(list_new[0])
    print(f"\n=== 特征信息 ===")
    print(f"每个 .npy 形状: {sample_feat.shape}")
    print(f"共保存 {len(list_new)} 个文件到: {directory}")
    print("完成!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='使用冻结的预训练模型直接提取帧级 SSL 特征 (支持 Wav2Vec2 / Whisper / HuBERT)'
    )
    parser.add_argument('--mode', type=str, default='train')
    parser.add_argument('--model_type', type=str, default='wav2vec2',
                        choices=['wav2vec2', 'whisper', 'hubert'],
                        help='预训练模型类型')
    parser.add_argument('--pretrained_model_path', type=str, required=True,
                        help='预训练模型路径 (如 facebook/wav2vec2-large-xlsr-53, openai/whisper-large-v3)')
    parser.add_argument('--trainval_label', type=str, required=True,
                        help='标签文件路径')
    parser.add_argument('--outdir', type=str, required=True,
                        help='SSL .npy 特征输出目录')
    parser.add_argument('--filename', type=str, default='ssl_feat_list',
                        help='输出的特征路径列表文件名 (不含 .txt)')
    parser.add_argument('--gpus', type=str, default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus

    print('Starting extraction')

    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir, exist_ok=True)

    Input_List = Get_filenames(args.trainval_label)
    extract(Input_List, args.filename, args.outdir, args.mode,
            args.model_type, args.pretrained_model_path)
      

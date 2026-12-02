"""ECG-FM for the benchmark (McKeen et al. 2025: wav2vec 2.0 + CMSC + RLM transformer, 90.9 M parameters; checkpoint
`mimic_iv_ecg_physionet_pretrained.pt` = pretrained on MIMIC-IV-ECG and the PhysioNet/CinC 2021 sources, i.e. PTB-XL,
Chapman, Ningbo, CPSC2018, CPSC-Extra and Georgia are *seen in pretraining*; CODE-15%, CODE-test, SPH, Chongqing are not).

Upstream ships this wrapper and its config commented out (clinical_ts/models/fm_ecg.py lines ~984-1090 and
clinical_ts/models/ecg_foundation_models/ecg_fm_config.py) because it needs fairseq-signals, which lives in a separate
Python 3.9 environment (~/fmenv, cluster/make_fmenv.sh). The code below is that upstream code verbatim, apart from the
imports. The patched main_lite_ecg.py imports this module lazily, only for `--architecture ecg_fm`, so the main
environment never needs fairseq-signals. Run arguments as in upstream run.sh: --input-size 5 --fs-model 500 --input-channels 12.
"""
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
from fairseq_signals.models.ecg_transformer import ECGTransformerFinetuningConfig, ECGTransformerFinetuningModel

from clinical_ts.utils.heads import LearnableQueryAttentionPoolingHead, LearnableQueryAttentionPoolingHeadConfig
from main_lite_base import FMWrapperBase

ECG_FM_CONFIG = ECGTransformerFinetuningConfig(
    data="",
    model_path="",
    normalize=False,
    filter=False,
    all_gather=False,
    encoder_layers=12,
    encoder_embed_dim=768,
    encoder_ffn_embed_dim=3072,
    encoder_attention_heads=12,
    layer_norm_first=False,
    dropout=0.0,
    attention_dropout=0.0,
    activation_dropout=0.1,
    encoder_layerdrop=0.0,
    dropout_input=0.0,
    dropout_features=0.0,
    apply_mask=False,
    mask_length=10,
    mask_prob=0.0,
    mask_selection="static",
    mask_other=0.0,
    no_mask_overlap=False,
    mask_min_space=1,
    mask_channel_length=10,
    mask_channel_prob=0.0,
    mask_channel_selection="static",
    mask_channel_other=0.0,
    no_mask_channel_overlap=False,
    mask_channel_min_space=1,
    extractor_mode="default",
    conv_feature_layers=[(256, 2, 2)] * 4,
    in_d=12,
    conv_bias=False,
    feature_grad_mult=0.0,
    conv_pos=128,
    conv_pos_groups=16,
    no_pretrained_weights=False,
    freeze_finetune_updates=0,
    final_dropout=0.0
)


class ECG_FM_Wrapper(FMWrapperBase):
    def __init__(self, num_classes, num_output_tokens, pretrained_path=None, eval_mode="finetuning_linear", lr=1e-3, discriminative_lr_factor=0.1):
        super().__init__(num_classes, num_output_tokens)

        assert eval_mode in ["finetuning_linear", "finetuning_nonlinear", "frozen", "linear"]
        self.eval_mode = eval_mode
        self.lr = lr
        self.discriminative_lr_factor = discriminative_lr_factor

        if pretrained_path:
            cfg = replace(ECG_FM_CONFIG, model_path=pretrained_path)
            print(f"Model path: {cfg.model_path}")

            self.model = ECGTransformerFinetuningModel.build_model(cfg, task=None)
            self.feature_dim = 768
        else:
            raise ValueError("ECG_FM_Wrapper requires a valid `pretrained_path` to load the encoder.")

        # Nonlinear head configuration
        nonlinear_head_config = LearnableQueryAttentionPoolingHeadConfig(
            multi_prediction=False,
            heads=16,
            bias=False
        )

        @dataclass
        class InputShape:
            channels: int
            length: int
            static_dim: int

        input_shape = InputShape(channels=self.feature_dim, length=0, static_dim=0)

        self.nonlinear_head = LearnableQueryAttentionPoolingHead(
            hparams_head=nonlinear_head_config,
            hparams_input_shape=input_shape,
            target_dim=num_classes
        )

        # Set evaluation mode
        if self.eval_mode == "finetuning_linear":
            self.head = nn.Linear(self.feature_dim, num_classes)
        elif self.eval_mode == "finetuning_nonlinear":
            self.head = self.nonlinear_head
        elif self.eval_mode == "frozen":
            self.head = self.nonlinear_head
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()
        else:
            self.head = nn.Linear(self.feature_dim, num_classes)
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

    def get_params(self):
        head_params = list(self.head.parameters())

        if self.eval_mode in ["frozen", "linear"]:
            return [{"params": head_params, "lr": self.lr}]

        encoder_params = []
        predictor_params = []
        feature_extractor_params = []

        for name, param in self.model.named_parameters():
            if "feature_extractor" in name:
                feature_extractor_params.append(param)
            elif "encoder.layers" in name:
                layer_num = int(name.split(".layers.")[1].split(".")[0])
                if layer_num < 6:
                    encoder_params.append(param)
                else:
                    predictor_params.append(param)
            elif "encoder.layer_norm" in name or "post_extract_proj" in name or "conv_pos" in name:
                encoder_params.append(param)
            elif "layer_norm" in name or "quantizer" in name or "project_q" in name or "final_proj" in name:
                predictor_params.append(param)

        print("Returning layer dependent learning rate from ECG_FM_Wrapper...")

        return [
            {"params": head_params, "lr": self.lr},
            {"params": predictor_params, "lr": self.lr * self.discriminative_lr_factor},
            {"params": encoder_params, "lr": self.lr * self.discriminative_lr_factor * self.discriminative_lr_factor},
            {"params": feature_extractor_params, "lr": self.lr * self.discriminative_lr_factor * self.discriminative_lr_factor}
        ]

    def forward(self, x, **kwargs):
        x = torch.nan_to_num(x)
        output_dict = self.model.extract_features(x, padding_mask=None)
        sequence_features = output_dict["x"]

        if self.eval_mode in ["frozen", "finetuning_nonlinear"]:
            output_dict = self.head(seq=sequence_features)
            x = output_dict["seq"]
        else:
            pooled_features = sequence_features.mean(dim=1)
            x = self.head(pooled_features)

        return torch.nan_to_num(x)

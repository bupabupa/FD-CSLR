import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

import utils
from modules import BiLSTMLayer, TemporalConv
from modules.memory_decoder import CrossFrameMemoryDecoder
from modules.prototype import collect_batch_posteriors
from modules.retrieval_head import RetrievalHead
from modules.r3d_encoder import R3DVideoEncoder


class TemporalTransformer(nn.Module):
    """Lightweight temporal transformer with length-masked padding."""

    def __init__(
        self,
        hidden_size,
        num_layers=2,
        nhead=8,
        dropout=0.1,
    ):
        super().__init__()
        hidden_size = int(hidden_size)
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if nhead < 1 or hidden_size % nhead != 0:
            nhead = 8 if hidden_size % 8 == 0 else 4 if hidden_size % 4 == 0 else 1
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=nhead,
            dim_feedforward=2 * hidden_size,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=int(num_layers),
            enable_nested_tensor=False,
        )

    @staticmethod
    def _positional_encoding(length, dim, device, dtype):
        position = torch.arange(
            length,
            device=device,
            dtype=dtype,
        ).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, dim, 2, device=device, dtype=dtype)
            * (-math.log(10000.0) / dim)
        )
        encoding = torch.zeros(
            length,
            dim,
            device=device,
            dtype=dtype,
        )
        encoding[:, 0::2] = torch.sin(position * div)
        if dim % 2 == 1:
            encoding[:, 1::2] = torch.cos(position * div[:-1])
        else:
            encoding[:, 1::2] = torch.cos(position * div)
        return encoding

    def forward(self, features, lengths):
        if features.ndim != 3:
            raise ValueError("features must have shape [T,B,D]")
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite")
        lengths = torch.as_tensor(
            lengths,
            device=features.device,
            dtype=torch.long,
        ).reshape(-1)
        if lengths.numel() != features.size(1):
            raise ValueError("lengths must have one value per batch item")
        time_steps = features.size(0)
        if (lengths < 0).any() or (lengths > time_steps).any():
            raise ValueError("lengths must be between zero and T")
        valid = (
            torch.arange(time_steps, device=features.device).view(1, -1)
            < lengths.view(-1, 1)
        )
        inputs = features.transpose(0, 1).to(dtype=torch.float32)
        inputs = inputs + self._positional_encoding(
            time_steps,
            features.size(-1),
            features.device,
            inputs.dtype,
        ).unsqueeze(0)
        outputs = self.encoder(
            inputs,
            src_key_padding_mask=~valid,
        )
        outputs = outputs.masked_fill(~valid.unsqueeze(-1), 0.0)
        return outputs.transpose(0, 1).to(dtype=features.dtype)


class RetrievalCSLRModel(nn.Module):
    """Independent retrieval-based continuous sign language recognizer.

    The model replaces VAC's fixed linear classifier with visual and lexical
    prototype retrieval. It preserves the frame-level CTC objective so that
    retrieval prototypes are learned without frame-level gloss annotations.
    """

    def __init__(
        self,
        num_classes,
        c2d_type="resnet18",
        conv_type=2,
        use_bn=False,
        hidden_size=1024,
        gloss_dict=None,
        loss_weights=None,
        backbone="resnet18",
        pretrained=True,
        beam_width=10,
        num_processes=10,
        rescorer_path=None,
        rescorer_alpha=0.0,
        rescorer_beta=0.0,
        text_embedding_dim=256,
        text_ngram_min=3,
        text_ngram_max=5,
        retrieval_slots=2,
        retrieval_temperature=0.1,
        text_gate_init=0.0,
        text_tail_bias=0.5,
        retrieval_confidence=0.1,
        class_prior_path=None,
        temporal_layers=2,
        temporal_heads=8,
        temporal_dropout=0.1,
        memory_decoder_enabled=False,
        memory_tokens=16,
        memory_layers=1,
        memory_heads=8,
        memory_dropout=0.1,
        memory_gate_init=0.1,
        r3d_input_size=112,
        r3d_preserve_temporal=True,
    ):
        super().__init__()
        if gloss_dict is None:
            raise ValueError("gloss_dict is required")
        self.num_classes = int(num_classes)
        self.supports_signer = False
        self.loss_weights = loss_weights or {}
        self.backbone_name = str(backbone).lower()
        if self.backbone_name in {"r3d18", "r3d_18", "r3d"}:
            self.conv2d = None
            self.conv1d = None
            self.video_encoder = R3DVideoEncoder(
                hidden_size=int(hidden_size),
                pretrained=bool(pretrained),
                input_size=int(r3d_input_size),
                preserve_temporal=bool(r3d_preserve_temporal),
            )
        elif self.backbone_name == "resnet18":
            self.video_encoder = None
            self.conv2d = getattr(models, c2d_type)(pretrained=bool(pretrained))
            self.conv2d.fc = nn.Identity()
            self.conv1d = TemporalConv(
                input_size=512,
                hidden_size=int(hidden_size),
                conv_type=int(conv_type),
                use_bn=bool(use_bn),
                num_classes=-1,
            )
        else:
            raise ValueError(
                "backbone must be resnet18 or r3d18"
            )
        self.temporal_model = TemporalTransformer(
            hidden_size=int(hidden_size),
            num_layers=int(temporal_layers),
            nhead=int(temporal_heads),
            dropout=float(temporal_dropout),
        )
        self.memory_decoder_enabled = bool(memory_decoder_enabled)
        self.memory_decoder = (
            CrossFrameMemoryDecoder(
                hidden_size=int(hidden_size),
                num_memory_tokens=int(memory_tokens),
                num_layers=int(memory_layers),
                nhead=int(memory_heads),
                dropout=float(memory_dropout),
                gate_init=float(memory_gate_init),
            )
            if self.memory_decoder_enabled
            else None
        )
        self.retrieval_head = RetrievalHead(
            num_classes=self.num_classes,
            feature_dim=int(hidden_size),
            gloss_dict=gloss_dict,
            text_embedding_dim=text_embedding_dim,
            text_ngram_min=text_ngram_min,
            text_ngram_max=text_ngram_max,
            retrieval_slots=retrieval_slots,
            temperature=retrieval_temperature,
            text_gate_init=text_gate_init,
            text_tail_bias=text_tail_bias,
            confidence_threshold=retrieval_confidence,
            class_prior_path=class_prior_path,
        )
        self.decoder = utils.Decode(
            gloss_dict,
            self.num_classes,
            "beam",
            beam_width=beam_width,
            num_processes=num_processes,
            rescorer_path=rescorer_path,
            rescorer_alpha=rescorer_alpha,
            rescorer_beta=rescorer_beta,
        )
        self.loss = {
            "CTCLoss": nn.CTCLoss(reduction="none", zero_infinity=False),
        }
        self.last_ctc_validity = {}

    def masked_bn(self, inputs, len_x):
        def pad(tensor, length):
            return torch.cat([
                tensor,
                tensor.new(
                    length - tensor.size(0),
                    *tensor.size()[1:],
                ).zero_(),
            ])

        x = torch.cat([
            inputs[len_x[0] * idx:len_x[0] * idx + lgt]
            for idx, lgt in enumerate(len_x)
        ])
        x = self.conv2d(x)
        x = torch.cat([
            pad(
                x[sum(len_x[:idx]):sum(len_x[:idx + 1])],
                len_x[0],
            )
            for idx, lgt in enumerate(len_x)
        ])
        return x

    def _ctc_branch_loss(
        self,
        logits,
        label,
        input_lengths,
        target_lengths,
        branch_name,
    ):
        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                "{} emissions contain non-finite values".format(branch_name)
            )
        valid_losses = []
        validity = []
        label_offset = 0
        for sample_idx, target_length in enumerate(
            target_lengths.cpu().int().tolist()
        ):
            target = label[
                label_offset:label_offset + target_length
            ].cpu().int()
            label_offset += target_length
            sample_log_probs = logits[
                :, sample_idx:sample_idx + 1, :
            ].log_softmax(dim=-1)
            sample_loss = self.loss["CTCLoss"](
                sample_log_probs,
                target,
                input_lengths[sample_idx:sample_idx + 1].cpu().int(),
                target_lengths[sample_idx:sample_idx + 1].cpu().int(),
            ).reshape(())
            sample_valid = torch.isfinite(sample_loss)
            validity.append(sample_valid.detach().cpu())
            if sample_valid:
                valid_losses.append(sample_loss)
        if not valid_losses:
            raise FloatingPointError(
                "{} produced no finite CTC losses".format(branch_name)
            )
        valid = torch.stack(validity)
        self.last_ctc_validity[branch_name] = valid
        return torch.stack(valid_losses).mean()

    def forward(
        self,
        x,
        len_x,
        label=None,
        label_lgt=None,
        decode=True,
        signer_ids=None,
    ):
        if self.video_encoder is not None:
            if x.ndim != 5:
                raise ValueError("R3D backbone requires video input [B,T,C,H,W]")
            encoder_output = self.video_encoder(x, len_x)
            visual_feat = encoder_output["features"]
            feat_len = encoder_output["feat_len"]
            framewise = x
        elif len(x.shape) == 5:
            batch, temp, channel, height, width = x.shape
            inputs = x.reshape(batch * temp, channel, height, width)
            framewise = self.masked_bn(inputs, len_x)
            framewise = framewise.reshape(batch, temp, -1).transpose(1, 2)
            conv1d_outputs = self.conv1d(framewise, len_x)
            visual_feat = conv1d_outputs["visual_feat"]
            feat_len = conv1d_outputs["feat_len"]
        else:
            framewise = x
            conv1d_outputs = self.conv1d(framewise, len_x)
            visual_feat = conv1d_outputs["visual_feat"]
            feat_len = conv1d_outputs["feat_len"]
        conv_retrieval = self.retrieval_head(visual_feat)
        conv_logits = conv_retrieval["logits"]
        sequence_features = self.temporal_model(visual_feat, feat_len)
        if self.memory_decoder is not None:
            memory_output = self.memory_decoder(
                sequence_features,
                feat_len,
            )
            decoded_features = memory_output["features"]
        else:
            memory_output = None
            decoded_features = sequence_features
        sequence_retrieval = self.retrieval_head(decoded_features)
        sequence_logits = sequence_retrieval["logits"]

        retrieval_alignment_loss = sequence_logits.sum() * 0.0
        text_alignment_loss = sequence_logits.sum() * 0.0
        retrieval_confidence = None
        if self.training and label is not None and label_lgt is not None:
            gamma, confidence = collect_batch_posteriors(
                conv_logits,
                label,
                label_lgt.cpu(),
                feature_lengths=feat_len.detach().cpu(),
                blank_id=0,
            )
            retrieval_alignment_loss = self.retrieval_head.alignment_loss(
                sequence_logits,
                gamma,
                confidence,
            )
            text_alignment_loss = self.retrieval_head.text_alignment_loss()
            retrieval_confidence = confidence

        recognized_sents = None
        conv_sents = None
        if not self.training and decode:
            recognized_sents = self.decoder.decode(
                sequence_logits,
                feat_len,
                batch_first=False,
                probs=False,
            )
            conv_sents = self.decoder.decode(
                conv_logits,
                feat_len,
                batch_first=False,
                probs=False,
            )

        return {
            "framewise_features": framewise,
            "visual_features": visual_feat,
            "temporal_features": sequence_features,
            "decoded_features": decoded_features,
            "memory_gate": (
                memory_output["gate"] if memory_output is not None else None
            ),
            "feat_len": feat_len,
            "conv_logits": conv_logits,
            "sequence_logits": sequence_logits,
            "retrieval_visual_similarity": conv_retrieval[
                "visual_similarity"
            ],
            "retrieval_text_similarity": conv_retrieval[
                "text_similarity"
            ],
            "retrieval_text_gate": sequence_retrieval["text_gate"],
            "retrieval_confidence": retrieval_confidence,
            "retrieval_alignment_loss": retrieval_alignment_loss,
            "text_alignment_loss": text_alignment_loss,
            "retrieval_regularization": (
                self.retrieval_head.memory_regularization()
            ),
            "conv_sents": conv_sents,
            "recognized_sents": recognized_sents,
        }

    def criterion_calculation(self, ret_dict, label, label_lgt):
        loss = ret_dict["sequence_logits"].sum() * 0.0
        self.last_ctc_validity = {}
        for name, weight in self.loss_weights.items():
            if name == "SeqCTC":
                loss = loss + weight * self._ctc_branch_loss(
                    ret_dict["sequence_logits"],
                    label,
                    ret_dict["feat_len"],
                    label_lgt,
                    "SeqCTC",
                )
            elif name == "ConvCTC":
                loss = loss + weight * self._ctc_branch_loss(
                    ret_dict["conv_logits"],
                    label,
                    ret_dict["feat_len"],
                    label_lgt,
                    "ConvCTC",
                )
            elif name == "RetrievalAlign":
                loss = loss + weight * ret_dict["retrieval_alignment_loss"]
            elif name == "TextAlign":
                loss = loss + weight * ret_dict["text_alignment_loss"]
            elif name == "RetrievalReg":
                loss = loss + weight * ret_dict["retrieval_regularization"]
            else:
                raise ValueError(
                    "unsupported retrieval model loss: {}".format(name)
                )
        return loss

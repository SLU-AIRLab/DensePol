from __future__ import annotations

import gc
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL as DiffusersAutoencoderKL
from diffusers import DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from .metrics import polarization_losses, polarization_metrics


# Reuse the CleanDIFT SD2.1 implementation (third_party/cleandift, as shipped by
# D3-Predictor) rather than maintaining a second U-Net. Only the polarization
# wrapper is new.
_OFFICIAL_DIR = Path(__file__).resolve().parents[2] / "third_party" / "cleandift"
if str(_OFFICIAL_DIR) not in sys.path:
    sys.path.insert(0, str(_OFFICIAL_DIR))

from src.layers import FeedForwardBlock, FourierFeatures, Linear, MappingNetwork  # noqa: E402
from src.min_sd21 import SD21UNetModel  # noqa: E402


DEFAULT_FEATURE_DIMS = {
    "mid": 1280,
    "us1": 1280,
    "us2": 1280,
    "us3": 1280,
    "us4": 1280,
    "us5": 1280,
    "us6": 1280,
    "us7": 640,
    "us8": 640,
    "us9": 640,
    "us10": 320,
}


class SD21UNetFeatureExtractor(SD21UNetModel):
    """Official SD2.1 U-Net with the D3 alignment features exposed."""

    def forward(
        self,
        sample: torch.Tensor,
        timesteps: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        added_cond_kwargs: dict | None = None,
        **_: object,
    ) -> dict[str, torch.Tensor]:
        timesteps = timesteps.expand(sample.shape[0])
        time_embedding = self.time_embedding(
            self.time_proj(timesteps).to(dtype=sample.dtype)
        )
        sample = self.conv_in(sample)

        s0 = sample
        sample, [s1, s2, s3] = self.down_blocks[0](
            sample, temb=time_embedding, encoder_hidden_states=encoder_hidden_states
        )
        sample, [s4, s5, s6] = self.down_blocks[1](
            sample, temb=time_embedding, encoder_hidden_states=encoder_hidden_states
        )
        sample, [s7, s8, s9] = self.down_blocks[2](
            sample, temb=time_embedding, encoder_hidden_states=encoder_hidden_states
        )
        sample, [s10, s11] = self.down_blocks[3](sample, temb=time_embedding)

        sample_mid = self.mid_block(
            sample, time_embedding, encoder_hidden_states=encoder_hidden_states
        )
        _, [us1, us2, us3] = self.up_blocks[0](
            hidden_states=sample_mid,
            temb=time_embedding,
            res_hidden_states_tuple=[s9, s10, s11],
        )
        _, [us4, us5, us6] = self.up_blocks[1](
            hidden_states=us3,
            temb=time_embedding,
            res_hidden_states_tuple=[s6, s7, s8],
            encoder_hidden_states=encoder_hidden_states,
        )
        _, [us7, us8, us9] = self.up_blocks[2](
            hidden_states=us6,
            temb=time_embedding,
            res_hidden_states_tuple=[s3, s4, s5],
            encoder_hidden_states=encoder_hidden_states,
        )
        _, [us10, us11, us12] = self.up_blocks[3](
            hidden_states=us9,
            temb=time_embedding,
            res_hidden_states_tuple=[s0, s1, s2],
            encoder_hidden_states=encoder_hidden_states,
        )
        output = self.conv_out(self.conv_act(self.conv_norm_out(us12)))
        return {
            "mid": sample_mid,
            "us1": us1,
            "us2": us2,
            "us3": us3,
            "us4": us4,
            "us5": us5,
            "us6": us6,
            "us7": us7,
            "us8": us8,
            "us9": us9,
            "us10": us10,
            "sample": output,
        }


class FFNStack(nn.Module):
    def __init__(self, dim: int, depth: int, expansion: float, condition_dim: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                FeedForwardBlock(
                    d_model=dim,
                    d_ff=int(dim * expansion),
                    d_cond_norm=condition_dim,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, features: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            features = layer(features, cond_norm=condition)
        return features


def _load_base_unet_state(
    base_model: str,
    local_files_only: bool,
) -> dict[str, torch.Tensor]:
    base_unet = UNet2DConditionModel.from_pretrained(
        base_model,
        subfolder="unet",
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=local_files_only,
    )
    state = {key: value.detach().cpu() for key, value in base_unet.state_dict().items()}
    del base_unet
    gc.collect()
    return state


def _build_prompt_embedding(
    base_model: str,
    prompt: str,
    local_files_only: bool,
) -> torch.Tensor:
    tokenizer = CLIPTokenizer.from_pretrained(
        base_model, subfolder="tokenizer", local_files_only=local_files_only
    )
    text_encoder = CLIPTextModel.from_pretrained(
        base_model,
        subfolder="text_encoder",
        torch_dtype=torch.float32,
        local_files_only=local_files_only,
    )
    tokens = tokenizer(
        [prompt],
        max_length=tokenizer.model_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).input_ids
    with torch.no_grad():
        embedding = text_encoder(tokens)[0].to(torch.bfloat16).cpu()
    del tokenizer, text_encoder
    gc.collect()
    return embedding


class _SD21Core(nn.Module):
    def __init__(
        self,
        base_model: str,
        prompt: str,
        local_files_only: bool,
        prompt_embedding: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.prompt = prompt
        self.local_files_only = local_files_only
        self.vae = DiffusersAutoencoderKL.from_pretrained(
            base_model,
            subfolder="vae",
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
            local_files_only=local_files_only,
        )
        self.vae.eval().requires_grad_(False)
        self.vae_scale = float(getattr(self.vae.config, "scaling_factor", 0.18215))
        if prompt_embedding is None:
            prompt_embedding = _build_prompt_embedding(
                base_model, prompt, local_files_only
            )
        self.register_buffer(
            "prompt_embedding", prompt_embedding.detach().to(torch.bfloat16), persistent=True
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        return self

    def encode_clean(self, image: torch.Tensor) -> torch.Tensor:
        # Use the posterior mode, not a VAE sample. This keeps the clean branch
        # deterministic at training and inference time.
        image = image.to(dtype=next(self.vae.parameters()).dtype)
        with torch.no_grad():
            latent = self.vae.encode(image).latent_dist.mode()
        return latent * self.vae_scale

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        # VAE parameters are frozen, but this call intentionally retains the
        # gradient with respect to `latent` for task-specific supervision.
        latent = latent.to(dtype=next(self.vae.parameters()).dtype)
        return self.vae.decode(latent / self.vae_scale, return_dict=False)[0]

    def conditioning(self, batch_size: int, dtype: torch.dtype, device: torch.device):
        return self.prompt_embedding.expand(batch_size, -1, -1).to(device=device, dtype=dtype)


class D3PolarizationModel(_SD21Core):
    """Noise-free D3 predictor plus frozen multi-timestep SD2.1 experts."""

    def __init__(
        self,
        base_model: str,
        prompt: str = "A polarization parameter map.",
        local_files_only: bool = True,
        t_min: int = 1,
        t_max: int = 999,
        num_t_bins: int = 3,
        initial_timestep: float = 261.0,
        learn_timestep: bool = True,
        adapter_depth: int = 3,
        adapter_expansion: float = 1.0,
        mapping_width: int = 256,
        mapping_depth: int = 2,
        mapping_ff: int = 768,
    ) -> None:
        prompt_embedding = _build_prompt_embedding(base_model, prompt, local_files_only)
        super().__init__(base_model, prompt, local_files_only, prompt_embedding)

        base_state = _load_base_unet_state(base_model, local_files_only)
        self.visual_expert = SD21UNetFeatureExtractor().to(torch.bfloat16)
        self.visual_expert.load_state_dict(base_state, strict=True)
        self.visual_expert.eval().requires_grad_(False)

        # Keep trainable weights in FP32; autocast supplies BF16 compute while
        # AdamW retains stable FP32 parameters and optimizer states.
        self.d3_predictor = SD21UNetFeatureExtractor()
        self.d3_predictor.load_state_dict(base_state, strict=True)
        del base_state
        gc.collect()

        self.time_features = FourierFeatures(1, mapping_width)
        self.time_projection = Linear(mapping_width, mapping_width, bias=False)
        self.mapping = MappingNetwork(mapping_depth, mapping_width, mapping_ff)
        self.adapters = nn.ModuleDict(
            {
                key: FFNStack(
                    dim=dimension,
                    depth=adapter_depth,
                    expansion=adapter_expansion,
                    condition_dim=mapping_width,
                )
                for key, dimension in DEFAULT_FEATURE_DIMS.items()
            }
        )
        self.timestep = nn.Parameter(
            torch.tensor(float(initial_timestep)), requires_grad=learn_timestep
        )
        self.t_min = int(t_min)
        self.t_max = int(t_max)
        self.num_t_bins = int(num_t_bins)
        if self.num_t_bins <= 0:
            raise ValueError("num_t_bins must be positive")
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            base_model,
            subfolder="scheduler",
            local_files_only=local_files_only,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.visual_expert.eval()
        return self

    def _sample_stratified_timesteps(self, batch_size: int, device: torch.device):
        span = self.t_max - self.t_min + 1
        bin_width = span / self.num_t_bins
        offsets = torch.arange(self.num_t_bins, device=device, dtype=torch.float32)
        timesteps = self.t_min + (offsets[None] + torch.rand(
            batch_size, self.num_t_bins, device=device
        )) * bin_width
        return timesteps.floor().long().clamp(self.t_min, self.t_max)

    @staticmethod
    def _tokens(features: torch.Tensor) -> torch.Tensor:
        return features.flatten(2).transpose(1, 2)

    def predict(self, rgb: torch.Tensor) -> torch.Tensor:
        clean_latent = self.encode_clean(rgb)
        batch_size = clean_latent.shape[0]
        predictor_dtype = next(self.d3_predictor.parameters()).dtype
        predictor_latent = clean_latent.to(predictor_dtype)
        condition = self.conditioning(batch_size, predictor_dtype, clean_latent.device)
        timestep = self.timestep.clamp(self.t_min, self.t_max).expand(batch_size)
        result = self.d3_predictor(
            predictor_latent,
            timestep,
            encoder_hidden_states=condition,
            added_cond_kwargs={},
        )["sample"]
        return self.decode(result)

    def forward(
        self,
        rgb: torch.Tensor,
        target: torch.Tensor,
        dolp_mask_threshold: float = 0.05,
        loss_mode: str = "legacy",
        target_representation: str = "circular",
    ) -> dict[str, torch.Tensor]:
        batch_size = rgb.shape[0]
        device = rgb.device
        clean_latent = self.encode_clean(rgb)
        timesteps = self._sample_stratified_timesteps(batch_size, device)
        flat_timesteps = timesteps.reshape(-1)
        num_timesteps = timesteps.shape[1]

        with torch.no_grad():
            repeated_latent = clean_latent[:, None].expand(
                -1, num_timesteps, -1, -1, -1
            ).reshape(batch_size * num_timesteps, *clean_latent.shape[1:])
            noise = torch.randn_like(repeated_latent)
            noisy_latent = self.noise_scheduler.add_noise(
                repeated_latent, noise, flat_timesteps
            )
            expert_condition = self.conditioning(
                batch_size * num_timesteps, noisy_latent.dtype, device
            )
            expert_features = self.visual_expert(
                noisy_latent,
                flat_timesteps,
                encoder_hidden_states=expert_condition,
                added_cond_kwargs={},
            )

        # The clean input, prompt, and learned timestep are identical for every
        # expert timestep. Compute this expensive trainable U-Net once, then
        # expand its features for the timestep-conditioned alignment adapters.
        predictor_dtype = next(self.d3_predictor.parameters()).dtype
        predictor_latent = clean_latent.to(predictor_dtype)
        clean_condition = self.conditioning(batch_size, predictor_dtype, device)
        clean_timestep = self.timestep.clamp(self.t_min, self.t_max).expand(batch_size)
        predictor_features = self.d3_predictor(
            predictor_latent,
            clean_timestep,
            encoder_hidden_states=clean_condition,
            added_cond_kwargs={},
        )

        normalized_time = (flat_timesteps.float() / float(self.t_max))[:, None]
        mapped_time = self.mapping(
            self.time_projection(self.time_features(normalized_time))
        )
        align_losses = []
        for key in DEFAULT_FEATURE_DIMS:
            student = self._tokens(predictor_features[key])
            student = student[:, None].expand(
                -1, num_timesteps, -1, -1
            ).reshape(batch_size * num_timesteps, *student.shape[1:])
            student = self.adapters[key](student, mapped_time)
            teacher = self._tokens(expert_features[key]).detach()
            align_losses.append(1.0 - F.cosine_similarity(student, teacher, dim=-1).mean())

        prediction = self.decode(predictor_features["sample"])
        task_losses = polarization_losses(
            prediction,
            target,
            dolp_mask_threshold=dolp_mask_threshold,
            loss_mode=loss_mode,
            target_representation=target_representation,
        )
        metrics = polarization_metrics(
            prediction.detach(), target,
            dolp_mask_threshold=dolp_mask_threshold,
            target_representation=target_representation,
        )
        return {
            "align": torch.stack(align_losses).sum(),
            **task_losses,
            **{f"metric_{key}": value for key, value in metrics.items()},
        }


class D3PolarizationPredictor(_SD21Core):
    """Inference-only predictor; does not allocate the frozen expert/adapters."""

    def __init__(
        self,
        base_model: str,
        prompt_embedding: torch.Tensor,
        timestep: float,
        prompt: str = "A polarization parameter map.",
        local_files_only: bool = True,
    ) -> None:
        super().__init__(base_model, prompt, local_files_only, prompt_embedding)
        base_state = _load_base_unet_state(base_model, local_files_only)
        self.d3_predictor = SD21UNetFeatureExtractor()
        self.d3_predictor.load_state_dict(base_state, strict=True)
        del base_state
        self.register_buffer("timestep", torch.tensor(float(timestep)), persistent=True)

    @torch.inference_mode()
    def predict(self, rgb: torch.Tensor) -> torch.Tensor:
        clean_latent = self.encode_clean(rgb)
        batch_size = clean_latent.shape[0]
        predictor_dtype = next(self.d3_predictor.parameters()).dtype
        predictor_latent = clean_latent.to(predictor_dtype)
        condition = self.conditioning(batch_size, predictor_dtype, clean_latent.device)
        result = self.d3_predictor(
            predictor_latent,
            self.timestep.expand(batch_size),
            encoder_hidden_states=condition,
            added_cond_kwargs={},
        )["sample"]
        return self.decode(result)

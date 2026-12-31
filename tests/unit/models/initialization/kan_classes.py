"""Which KAN-family classes are KAN layers, written down independently of the marker code.

A KAN layer owns its spline or basis parameters together with the base conv/linear path
applied to the same input; ``model.initialization`` never writes inside one. A composite
only holds KAN layers (plus its own projections, which stay targets). ``source_scan``
lists every KAN-family class in ``src/spectramr/models`` so a new one must be filed here.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

MODELS = Path(__file__).resolve().parents[4] / "src" / "spectramr" / "models"

_KAN_NAME = re.compile(r"KAN|Kan|KA[GLCBJ]N|Spline|GRAM|Cheby|Jacobi(?!an)|Bernstein")

#: Keys are ``<module path under models>.<ClassName>``.
KAN_LAYERS = frozenset(
    {
        "blocks.embeddings.FourierKANPositionalEmbedding",
        "blocks.kan_layer.KANLayer",
        "diffusion.simple_enhanced_diffusion.KANLayer",
        "edge.quantization.QKANLayer",
        "experimental.mk_recon.KANLinear",
        "experimental.wavelet_kan.WaveletKANLinear",
        "generators.attention_variants._KANLayer",
        "generators.kan_vae_generator.KANLayer",
        "layers.kan.complex_kan.ComplexFastKANConvLayer",
        "layers.kan.fastkanconv.FastKANConvLayer",
        "layers.kan.fastkanconv.SplineConv2D",
        "layers.kan.fourier_basis.FourierKANConv2DLayer",
        "layers.kan.wavelet_basis.WaveletKANConv2DLayer",
        "spectral.fourier_kan.FourierKANLayer",
        "spectral.varnet_kan.Conv2DKAN",
    }
    | {
        f"layers.kan.kan_convs.{name}"
        for name in (
            "fast_kan_conv.FastKANConv1DLayer",
            "fast_kan_conv.FastKANConv2DLayer",
            "fast_kan_conv.FastKANConv3DLayer",
            "fast_kan_conv.FastKANConvNDLayer",
            "fast_kan_conv.FourierKANConv2DLayer",
            "fast_kan_conv.FourierKANConvNDLayer",
            "kagn_bottleneck_conv.BottleNeckKAGNConv1DLayer",
            "kagn_bottleneck_conv.BottleNeckKAGNConv2DLayer",
            "kagn_bottleneck_conv.BottleNeckKAGNConv3DLayer",
            "kagn_bottleneck_conv.BottleNeckKAGNConvNDLayer",
            "kagn_bottleneck_conv.KAGNExpert",
            "kagn_bottleneck_conv.MoEBottleNeckKAGNConv1DLayer",
            "kagn_bottleneck_conv.MoEBottleNeckKAGNConv2DLayer",
            "kagn_bottleneck_conv.MoEBottleNeckKAGNConv3DLayer",
            "kagn_bottleneck_conv.MoEBottleNeckKAGNConvND",
            "kabn_conv.KABNConv1DLayer",
            "kabn_conv.KABNConv2DLayer",
            "kabn_conv.KABNConv3DLayer",
            "kabn_conv.KABNConvNDLayer",
            "kacn_conv.KACNConv1DLayer",
            "kacn_conv.KACNConv2DLayer",
            "kacn_conv.KACNConv3DLayer",
            "kacn_conv.KACNConvNDLayer",
            "kagn_conv.KAGNConv1DLayer",
            "kagn_conv.KAGNConv2DLayer",
            "kagn_conv.KAGNConv3DLayer",
            "kagn_conv.KAGNConvNDLayer",
            "kagn_conv_v2.KAGNConv1DLayerV2",
            "kagn_conv_v2.KAGNConv2DLayerV2",
            "kagn_conv_v2.KAGNConv3DLayerV2",
            "kagn_conv_v2.KAGNConvNDLayerV2",
            "kajn_conv.KAJNConv1DLayer",
            "kajn_conv.KAJNConv2DLayer",
            "kajn_conv.KAJNConv3DLayer",
            "kajn_conv.KAJNConvNDLayer",
            "kaln_conv.KALNConv1DLayer",
            "kaln_conv.KALNConv2DLayer",
            "kaln_conv.KALNConv3DLayer",
            "kaln_conv.KALNConvNDLayer",
            "kan_conv.KANConv1DLayer",
            "kan_conv.KANConv2DLayer",
            "kan_conv.KANConv3DLayer",
            "relukan_bottleneck_conv.BottleNeckReLUConvNDLayer",
            "relukan_bottleneck_conv.BottleNeckReLUKANConv1DLayer",
            "relukan_bottleneck_conv.BottleNeckReLUKANConv2DLayer",
            "relukan_bottleneck_conv.BottleNeckReLUKANConv3DLayer",
            "relukan_conv.ReLUConvNDLayer",
            "relukan_conv.ReLUKANConv1DLayer",
            "relukan_conv.ReLUKANConv2DLayer",
            "relukan_conv.ReLUKANConv3DLayer",
            "wav_kan.WavKANConv1DLayer",
            "wav_kan.WavKANConv2DLayer",
            "wav_kan.WavKANConv3DLayer",
            "wav_kan.WavKANConvNDLayer",
            "wav_kan.WaveletConvND",
            "wav_kan.WaveletConvNDFast",
            "wav_kan.WaveletConvNDFastPlusOne",
            "kans.layers.BernsteinKANLayer",
            "kans.layers.BottleNeckGRAMLayer",
            "kans.layers.ChebyKANLayer",
            "kans.layers.FastKANLayer",
            "kans.layers.GRAMLayer",
            "kans.layers.JacobiKANLayer",
            "kans.layers.KALNLayer",
            "kans.layers.KANLayer",
            "kans.layers.ReLUKANLayer",
            "kans.layers.WavKANLayer",
        )
    }
)

#: Basis functions owned by a KAN layer; they hold no Conv/Linear, so there is nothing to mark.
KAN_BASES = frozenset(
    {
        "layers.kan.fastkanconv.BSplineFunction",
        "layers.kan.fastkanconv.ChebyshevFunction",
        "layers.kan.fastkanconv.FourierBasisFunction",
        "layers.kan.fastkanconv.PolynomialFunction",
        "layers.kan.fastkanconv.RadialBasisFunction",
        "layers.kan.fourier_basis.FourierBasis",
        "layers.kan.wavelet_basis.WaveletBasis",
        "layers.kan.kan_convs.kan_conv.SplineActivation",
        "layers.kan.kan_convs.kans.layers.SplineLinear",
        "layers.kan.kan_convs.kans.utils.RadialBasisFunction",
        "spectral.varnet_kan.SplineBasis",
    }
)

#: Blocks and models built around KAN layers; their own convs/linears stay targets.
KAN_COMPOSITES = frozenset(
    {
        "blocks.dual_domain_attention_kan.KANGatedDualDomainAttention",
        "blocks.embeddings.AdvancedKANPositionalEmbedding",
        "blocks.embeddings.HybridFourierKANEmbedding",
        "blocks.embeddings.KANTimeEmbedding",
        "blocks.kan_mlp.KANMLP",
        "diffusion.architectures.kan_blocks.DoubleConvWithKAN",
        "diffusion.architectures.kan_blocks.DownWithKAN",
        "diffusion.architectures.kan_blocks.UpWithKAN",
        "diffusion.architectures.kan_unet.RefinedKANUNet",
        "diffusion.diffusion_parts.kan_diffusion.ColdDiffusionKAN",
        "diffusion.diffusion_parts.kan_diffusion.ComplexKanBlock",
        "diffusion.diffusion_parts.kan_diffusion.DiffusionKAN",
        "diffusion.simple_enhanced_diffusion.SimpleGaussianKANDiffusionUNet",
        "diffusion.simple_enhanced_diffusion.SimpleKANTimeEmbedding",
        "encoders.kan_encoder.KANBlock",
        "encoders.kan_encoder.KANEncoder",
        "experimental.implicit_kan.ImplicitKAN",
        "experimental.mk_recon.KANResidualBlock",
        "gans.kan_gan.KANDiscriminator",
        "gans.kan_gan.KANGenerator",
        "generators.kan_growth_law.KanGrowthLaw",
        "gans.stylegan_kan.StyleGANKANDiscriminator",
        "gans.stylegan_kan.StyleGANKANGenerator",
        "gans.stylegan_kan.StyleKANGAN",
        "gans.stylegan_variants.StyleGANKANGenerator",
        "gans.stylegan_variants.StyleKANMLP",
        "gans.swin_kan_gan.FeedForwardKAN",
        "gans.swin_kan_gan.SwinKANGenerator",
        "gans.swin_kan_gan.SwinTransformerKANBlock",
        "gans.swin_transformer_kan.KANFeedForward",
        "gans.swin_transformer_kan.KanSwinBlock",
        "gans.swin_transformer_kan.SwinKANGAN",
        "gans.vit_kan_gan.FeedForwardKAN",
        "gans.vit_kan_gan.TransformerKAN",
        "gans.vit_kan_gan.ViTKANGenerator",
        "generators.attention_variants.ViTKANGenerator",
        "generators.diff_varnet_kan.ComplexKANUnrolledBlock",
        "generators.diff_varnet_kan.DiffVarNetKAN",
        "generators.kan_vae_generator.KANDecoder",
        "generators.kan_vae_generator.KANEncoder",
        "generators.kan_vae_generator.KANVAEGenerator",
        "generators.kan_variants.MoEKANGenerator",
        "generators.swin_diff_rec_kan.KANResBlock",
        "generators.swin_diff_rec_kan.SwinDiffRecKAN",
        "layers.kan.kanu_net.KANBottleneck",
        "layers.kan.kanu_net.KANU_Net",
        "layers.kan.kan_convs.attention_conv.KANFocalModulationND",
        "layers.kan.kan_convs.attention_conv.RoPESelfKANtentionND",
        "layers.kan.kan_convs.attention_conv.SelfKANtentionND",
        "layers.kan.kan_convs.kagn_bottleneck_conv.KAGNMoE",
        "layers.kan.kan_convs.moe_kan.MoEKANConvBase",
        "spectral.fourier_kan.KANBlock",
        "spectral.fourier_kan_swin.FourierKANSwin",
        "spectral.fourier_kan_swin.SwinKANBlock",
        "spectral.kan_inr.KANINR",
        "spectral.varnet_kan.VarNetKAN",
        "spectral.varnet_kan.VarNetKANBlock",
        "topological.graph_kan.GraphKAN",
        "topological.graph_kan.GraphKANLayer",
        "topological.swin_mamba_kan.SwinMambaKAN",
        "topological.swin_mamba_kan.SwinMambaKANBlock",
        "transformer.components.KANFeedForward",
        "transformer.components.StandardViTWithKAN",
        "transformer.components.TransformerBlockWithKAN",
        "vae.fourier_kan_decoder.FourierKANDecoder",
        "vae.fourier_kan_encoder.FourierKANEncoder",
        "vae.fourier_kan_vae.FourierKANVAE",
        "vae.wavelet_kan_decoder.WaveletKANDecoder",
        "vae.wavelet_kan_encoder.WaveletKANEncoder",
        "vae.wavelet_kan_vae.WaveletKANVAE",
    }
    | {
        # Attention and focal modulation whose q/k/v are KAN convs; own projections stay.
        f"layers.kan.kan_convs.attention_conv.{prefix}{kind}{dim}"
        for prefix, kinds in (
            ("", ("SelfKAGNtention", "SelfReLUKANtention", "KAGNFocalModulation")),
            ("BottleNeck", ("SelfKAGNtention", "SelfReLUKANtention", "KAGNFocalModulation")),
            ("RoPEBottleNeck", ("SelfKAGNtention",)),
        )
        for kind in kinds
        for dim in ("1D", "2D", "3D")
    }
    | {
        # Gated mixtures of identical KAN-conv experts.
        f"layers.kan.kan_convs.moe_kan.MoE{kind}Conv{dim}Layer"
        for kind in ("FastKAN", "FullBottleneckKAGN", "KACN", "KAGN", "KALN", "KAN", "WavKAN")
        for dim in ("1D", "2D", "3D")
    }
    | {
        # Sequential stacks of one KAN linear-layer family.
        f"layers.kan.kan_convs.kans.kan.{name}"
        for name in (
            *("BottleNeckKAGN", "FastKAN", "KABN", "KACN", "KAGN", "KAJN", "KALN", "KAN"),
            *("L1", "ReLUKAN", "WavKAN"),
        )
    }
)

#: Matched by the scan, but not KAN at all.
NOT_KAN = frozenset(
    {
        # Config-only parameter bundles (BackboneParams dataclasses): no weights, no layers.
        "generators.backbone_params.conv_hybrid.SwinDiffRecKANParams",
        "generators.backbone_params.varnet.DiffVarNetKANParams",
        "edge.quantization.SplineQuantizer",
        "layers.kan.kanu_net.DoubleConv",
        "layers.kan.kanu_net.Down",
        "layers.kan.kanu_net.OutConv",
        "layers.kan.kanu_net.Up",
        "layers.kan.kan_convs.moe_utils.SparseDispatcher",
        "layers.kan.kan_convs.utils.NoiseInjection",
    }
)


def source_scan() -> set[str]:
    """Every class under ``models/`` with a KAN-family name or living in ``layers/kan``."""
    found: set[str] = set()
    for path in MODELS.rglob("*.py"):
        rel = path.relative_to(MODELS).with_suffix("")
        dotted = ".".join(rel.parts)
        in_kan_pkg = rel.parts[:2] == ("layers", "kan")
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ClassDef) and (in_kan_pkg or _KAN_NAME.search(node.name)):
                found.add(f"{dotted}.{node.name}")
    return found

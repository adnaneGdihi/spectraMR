import Base
import ./model.bend as M

# Intent: a k-space cold-diffusion arm builds the attention its YAML declares, at the site
# its registration names, or refuses; nothing is dropped or replaced in silence
# (non-negotiables 3 and 17; the C8 ruling and the owner decisions of 2026-11-22). The
# k-space attention registry owns the vocabulary and attention_plan the decision, for the
# generator, ComplexUNet, the audit, the kwarg readership and the energy probe alike. A
# declared registered name is built as declared: on the complex seam in the down and up
# blocks when it is registered at both, at the bottleneck when it is registered only
# there; on the real unet seam (ConfigurableResidualBlock) only when its own vocabulary
# holds the name. A name nothing registers refuses, and so does a name registered at only
# part of the down/up pair. A backbone builds block attention only through a seam it is
# listed with (a positive table that fails closed), so a backbone with no seam, and unet
# under force_pure_kspace (PureKSpaceUNet), refuse every name but none. The default is
# none on every backbone; it fires only when attention_type is undeclared, and the plan
# records it as the default (constitution Article 6). The Fourier bridge builds its
# phase-safe attention exactly when the arm builds an attention and the bridge output has
# two or more complex coils (out_channels >= 4); below that the plan records the bridge as
# not built and why (owner decision RECORD). A Fourier bridge converts k-space to images at
# run time; unet under force_pure_kspace builds PureKSpaceUNet and has none, nor has a
# network built outside a bridge. bridge_only builds no block attention, only the bridge
# attention: it is built on any backbone that has a Fourier bridge, with or without a block
# seam, and refuses where the bridge has fewer than two complex coils or is absent, since
# it would build no attention at all (owner decisions of 2026-11-22). Owned by a human.
#
# Scope: proved of attention_plan with its helpers attention_sites, attention_seam, _sites
# and fourier_bridge_built (models/blocks/attention_plan.py). The differential test
# (test_bend_attention_selection.py) supplies from live code, per declared name,
# membership of registered_kspace_attention, the registered positions and builds_block of
# kspace_attention_entry, and membership of AttentionType (the real seam's vocabulary). It
# states itself, rather than reading attention_seam or BRIDGE_MIN_OUT_CHANNELS, the seam of
# each backbone (complex_unet complex; unet none under force_pure_kspace, complex under
# use_complex_conv, real otherwise; every other backbone none) and the width class of
# out_channels (None: no Fourier bridge; >= 4: wide; else thin), and the model states that
# unet under force_pure_kspace has no Fourier bridge, so a drifted seam table, bridge rule
# or threshold disagrees with the model. It binds the model on every registered name at
# every position, one unregistered name and the absent declaration, crossed with every
# chain and registered backbone, force_pure_kspace and use_complex_conv unset, false and
# true, and out_channels None, 1, 2, 3, 4 and 8; and on every loadable
# experiments/inprogress kspace_cold_diffusion arm through plan_facts.attention, which reads
# the arguments with attention_plan_args, the reader the audit witness uses. NOT covered:
# incompatible_domain_refused (the registry still records feature domains, but no live
# block supports a single domain; owner decision of 2026-11-22 to omit it until one does);
# whether each caller hands attention_plan the arm's own values; the callers that read
# attention_sites alone (the kwarg readership, the kan_dual_domain_kwargs check), which do
# not judge the bridge; the module each name builds, its feature-domain check in
# build_kspace_attention and its kan_dual_domain_kwargs.

# The seam table, positive: only the listed backbones have one.
def spec_seam(+b: M.Backbone, pure: Bool, cc: Bool) -> M.Seam:
  match b:
    case M.ComplexUnet{}:
      M.ComplexSeam{}
    case M.Unet{}:
      match pure:
        case True{}:
          M.NoSeam{}
        case False{}:
          match cc:
            case True{}:
              M.ComplexSeam{}
            case False{}:
              M.RealSeam{}
    case M.OtherBackbone{}:
      M.NoSeam{}

# The Fourier bridge: every backbone has one but unet under force_pure_kspace.
def spec_reach(+b: M.Backbone, pure: Bool, +wd: M.Width) -> M.Width:
  match b:
    case M.ComplexUnet{}:
      wd
    case M.Unet{}:
      match pure:
        case True{}:
          M.Outside{}
        case False{}:
          wd
    case M.OtherBackbone{}:
      wd

def spec_built(b: Bool) -> M.Site:
  match b:
    case True{}:
      M.On{}
    case False{}:
      M.Off{}

# A site holds a module of the name unless the name is none or registers no module.
def spec_module(+k: M.Role, builds: Bool) -> M.Site:
  match k:
    case M.IsNone{}:
      M.Off{}
    case M.BridgeOnly{}:
      spec_built(builds)
    case M.Plain{}:
      spec_built(builds)

# On the complex seam: registered at down and up, the blocks; at the bottleneck alone,
# there; any other part of the down/up pair, a refusal.
def spec_registered(+k: M.Role, down: Bool, up: Bool, bott: Bool, builds: Bool) -> M.Sites:
  match down:
    case True{}:
      match up:
        case True{}:
          M.At{spec_module(k, builds), M.Off{}}
        case False{}:
          M.Cannot{M.HalfRegistered{}}
    case False{}:
      match up:
        case True{}:
          M.Cannot{M.HalfRegistered{}}
        case False{}:
          match bott:
            case True{}:
              M.At{M.Off{}, spec_module(k, True{})}
            case False{}:
              M.Cannot{M.HalfRegistered{}}

# Where a registered name builds on a seam, or why it cannot: no seam builds only none and
# bridge_only (no block either way), the real seam only its own vocabulary.
def spec_sites(+s: M.Seam, +k: M.Role, real: Bool, down: Bool, up: Bool, bott: Bool, builds: Bool) -> M.Sites:
  match s:
    case M.NoSeam{}:
      match k:
        case M.IsNone{}:
          M.At{M.Off{}, M.Off{}}
        case M.BridgeOnly{}:
          M.At{M.Off{}, M.Off{}}
        case M.Plain{}:
          M.Cannot{M.NoAttentionSeam{}}
    case M.RealSeam{}:
      match real:
        case True{}:
          M.At{spec_module(k, True{}), M.Off{}}
        case False{}:
          M.Cannot{M.NotRealVocabulary{}}
    case M.ComplexSeam{}:
      spec_registered(k, down, up, bott, builds)

# The bridge for none: never built.
def spec_none_bridge(+wd: M.Width) -> M.Bridge:
  match wd:
    case M.Outside{}:
      M.NoFourierBridge{}
    case M.Wide{}:
      M.NamesNone{}
    case M.Thin{}:
      M.NamesNone{}

# The bridge for an attention: built at two or more complex coils, else recorded narrow.
def spec_attention_bridge(+wd: M.Width) -> M.Bridge:
  match wd:
    case M.Outside{}:
      M.NoFourierBridge{}
    case M.Wide{}:
      M.Built{}
    case M.Thin{}:
      M.Narrow{}

# bridge_only builds the bridge attention or refuses, narrow or with no Fourier bridge; it
# has no other attention to build.
def spec_bridge(+k: M.Role, +wd: M.Width, +s: M.Src, +bl: M.Site, +bo: M.Site) -> M.Out:
  match k:
    case M.IsNone{}:
      M.Plan{s, bl, bo, spec_none_bridge(wd)}
    case M.BridgeOnly{}:
      match wd:
        case M.Outside{}:
          M.Refused{M.BridgeAbsent{}}
        case M.Wide{}:
          M.Plan{s, bl, bo, M.Built{}}
        case M.Thin{}:
          M.Refused{M.BridgeNeedsCoils{}}
    case M.Plain{}:
      M.Plan{s, bl, bo, spec_attention_bridge(wd)}

def spec_finish(+s: M.Src, +k: M.Role, +wd: M.Width, +st: M.Sites) -> M.Out:
  match st:
    case M.Cannot{+y}:
      M.Refused{y}
    case M.At{+bl, +bo}:
      spec_bridge(k, wd, s, bl, bo)

def spec_planned(+s: M.Src, +n: M.Name, +sm: M.Seam, +wd: M.Width) -> M.Out:
  match n:
    case M.Name{+k, +real, +down, +up, +bott, +builds}:
      spec_finish(s, k, wd, spec_sites(sm, k, real, down, up, bott, builds))

# The whole policy: an undeclared attention_type plans none, as the default; a declared
# registered name plans where it is registered; an unregistered name refuses.
def spec_decide(+d: M.Decl, +b: M.Backbone, +pure: Bool, +cc: Bool, +wd: M.Width) -> M.Out:
  match d:
    case M.Absent{}:
      spec_planned(M.Default{}, M.Name{M.IsNone{}, True{}, True{}, True{}, False{}, False{}}, spec_seam(b, pure, cc), spec_reach(b, pure, wd))
    case M.Says{+n}:
      spec_planned(M.Declared{}, n, spec_seam(b, pure, cc), spec_reach(b, pure, wd))
    case M.Unregistered{}:
      M.Refused{M.Unknown{}}

# The model is the policy, on every input.
law model_is_spec:
  for +d: M.Decl
  for +b: M.Backbone
  for +pure: Bool
  for +cc: Bool
  for +wd: M.Width
  {M.decide(d, b, pure, cc, wd) == spec_decide(d, b, pure, cc, wd) : M.Out}

# A declared registered attention is built as declared, at the site its registration
# names, and recorded as declared: on the complex seam (complex_unet, or unet with a
# complex conv) in the down/up blocks when registered at both (a module when it builds
# one), at the bottleneck when registered only there; on the real unet seam in the blocks
# when its vocabulary holds it.
law declared_attention_is_built:
  for +real: Bool
  for +bott: Bool
  for +builds: Bool
  for +pure: Bool
  for +cc: Bool
  for +wd: M.Width
  {[M.decide(M.Says{M.Name{M.Plain{}, real, True{}, True{}, bott, builds}}, M.ComplexUnet{}, pure, cc, wd), M.decide(M.Says{M.Name{M.Plain{}, real, False{}, False{}, True{}, builds}}, M.ComplexUnet{}, pure, cc, wd), M.decide(M.Says{M.Name{M.Plain{}, real, True{}, True{}, bott, builds}}, M.Unet{}, False{}, True{}, wd), M.decide(M.Says{M.Name{M.Plain{}, True{}, True{}, True{}, bott, builds}}, M.Unet{}, False{}, False{}, wd)] == [M.Plan{M.Declared{}, spec_built(builds), M.Off{}, spec_attention_bridge(wd)}, M.Plan{M.Declared{}, M.Off{}, M.On{}, spec_attention_bridge(wd)}, M.Plan{M.Declared{}, spec_built(builds), M.Off{}, spec_attention_bridge(wd)}, M.Plan{M.Declared{}, M.On{}, M.Off{}, spec_attention_bridge(wd)}] : List<M.Out>}

# A name nothing registers refuses on every backbone and width, never falling to none;
# a registered one (none, which every backbone builds) is planned.
law unknown_attention_refused:
  for +b: M.Backbone
  for +pure: Bool
  for +cc: Bool
  for +wd: M.Width
  {[M.decide(M.Unregistered{}, b, pure, cc, wd), M.decide(M.Says{M.Name{M.IsNone{}, True{}, True{}, True{}, False{}, False{}}}, b, pure, cc, wd)] == [M.Refused{M.Unknown{}}, M.Plan{M.Declared{}, M.Off{}, M.Off{}, spec_none_bridge(spec_reach(b, pure, wd))}] : List<M.Out>}

# A backbone with no attention seam (any backbone the seam table does not list, and unet
# under force_pure_kspace) refuses every attention but none and bridge_only, whatever its
# registration; it builds none as declared, and bridge_only builds the bridge attention
# where a Fourier bridge with two or more complex coils exists (any unlisted backbone),
# with no block attention.
law seamless_backbone_refuses_attention:
  for +real: Bool
  for +down: Bool
  for +up: Bool
  for +bott: Bool
  for +builds: Bool
  for +pure: Bool
  for +cc: Bool
  for +wd: M.Width
  {[M.decide(M.Says{M.Name{M.Plain{}, real, down, up, bott, builds}}, M.OtherBackbone{}, pure, cc, wd), M.decide(M.Says{M.Name{M.Plain{}, real, down, up, bott, builds}}, M.Unet{}, True{}, cc, wd), M.decide(M.Says{M.Name{M.IsNone{}, real, down, up, bott, builds}}, M.OtherBackbone{}, pure, cc, wd), M.decide(M.Says{M.Name{M.IsNone{}, real, down, up, bott, builds}}, M.Unet{}, True{}, cc, wd), M.decide(M.Says{M.Name{M.BridgeOnly{}, real, down, up, bott, builds}}, M.OtherBackbone{}, pure, cc, M.Wide{})] == [M.Refused{M.NoAttentionSeam{}}, M.Refused{M.NoAttentionSeam{}}, M.Plan{M.Declared{}, M.Off{}, M.Off{}, spec_none_bridge(wd)}, M.Plan{M.Declared{}, M.Off{}, M.Off{}, M.NoFourierBridge{}}, M.Plan{M.Declared{}, M.Off{}, M.Off{}, M.Built{}}] : List<M.Out>}

# The real unet seam (ConfigurableResidualBlock) builds a name only when its own
# vocabulary (AttentionType) holds it, wherever the k-space registry places it; any other
# registered name refuses there.
law real_unet_builds_only_its_vocabulary:
  for +k: M.Role
  for +down: Bool
  for +up: Bool
  for +bott: Bool
  for +builds: Bool
  for +wd: M.Width
  {[M.decide(M.Says{M.Name{k, False{}, down, up, bott, builds}}, M.Unet{}, False{}, False{}, wd), M.decide(M.Says{M.Name{M.Plain{}, True{}, down, up, bott, builds}}, M.Unet{}, False{}, False{}, wd)] == [M.Refused{M.NotRealVocabulary{}}, M.Plan{M.Declared{}, M.On{}, M.Off{}, spec_attention_bridge(wd)}] : List<M.Out>}

# On the complex seam a name registered at only part of the down/up pair (or nowhere)
# refuses; one registered at the bottleneck alone builds there.
law half_registered_refused:
  for +k: M.Role
  for +real: Bool
  for +bott: Bool
  for +builds: Bool
  for +pure: Bool
  for +cc: Bool
  for +wd: M.Width
  {[M.decide(M.Says{M.Name{k, real, True{}, False{}, bott, builds}}, M.ComplexUnet{}, pure, cc, wd), M.decide(M.Says{M.Name{k, real, False{}, True{}, bott, builds}}, M.ComplexUnet{}, pure, cc, wd), M.decide(M.Says{M.Name{k, real, False{}, False{}, False{}, builds}}, M.ComplexUnet{}, pure, cc, wd), M.decide(M.Says{M.Name{M.Plain{}, real, False{}, False{}, True{}, builds}}, M.ComplexUnet{}, pure, cc, wd)] == [M.Refused{M.HalfRegistered{}}, M.Refused{M.HalfRegistered{}}, M.Refused{M.HalfRegistered{}}, M.Plan{M.Declared{}, M.Off{}, M.On{}, spec_attention_bridge(wd)}] : List<M.Out>}

# The default, none, fires only when attention_type is undeclared, on every backbone, and
# is recorded as the default; none declared is the same plan, recorded as declared.
law default_only_when_undeclared:
  for +b: M.Backbone
  for +pure: Bool
  for +cc: Bool
  for +wd: M.Width
  {[M.decide(M.Absent{}, b, pure, cc, wd), M.decide(M.Says{M.Name{M.IsNone{}, True{}, True{}, True{}, False{}, False{}}}, b, pure, cc, wd)] == [M.Plan{M.Default{}, M.Off{}, M.Off{}, spec_none_bridge(spec_reach(b, pure, wd))}, M.Plan{M.Declared{}, M.Off{}, M.Off{}, spec_none_bridge(spec_reach(b, pure, wd))}] : List<M.Out>}

# The bridge attention is built exactly when the arm builds an attention (at the blocks,
# at the bottleneck or on the real seam) and the bridge has two or more complex coils;
# below that it is recorded narrow, without a Fourier bridge (outside a bridge, or
# PureKSpaceUNet under force_pure_kspace) it is not built, and none never builds it.
law bridge_built_iff_attention_and_multicoil:
  for +real: Bool
  for +bott: Bool
  for +builds: Bool
  for +pure: Bool
  for +cc: Bool
  {[M.decide(M.Says{M.Name{M.Plain{}, real, True{}, True{}, bott, builds}}, M.ComplexUnet{}, pure, cc, M.Wide{}), M.decide(M.Says{M.Name{M.Plain{}, real, True{}, True{}, bott, builds}}, M.ComplexUnet{}, pure, cc, M.Thin{}), M.decide(M.Says{M.Name{M.Plain{}, real, True{}, True{}, bott, builds}}, M.ComplexUnet{}, pure, cc, M.Outside{}), M.decide(M.Says{M.Name{M.Plain{}, real, False{}, False{}, True{}, builds}}, M.ComplexUnet{}, pure, cc, M.Wide{}), M.decide(M.Says{M.Name{M.Plain{}, True{}, True{}, True{}, bott, builds}}, M.Unet{}, False{}, False{}, M.Wide{}), M.decide(M.Says{M.Name{M.IsNone{}, real, True{}, True{}, bott, builds}}, M.ComplexUnet{}, pure, cc, M.Wide{}), M.decide(M.Absent{}, M.ComplexUnet{}, pure, cc, M.Wide{}), M.decide(M.Absent{}, M.Unet{}, True{}, cc, M.Wide{})] == [M.Plan{M.Declared{}, spec_built(builds), M.Off{}, M.Built{}}, M.Plan{M.Declared{}, spec_built(builds), M.Off{}, M.Narrow{}}, M.Plan{M.Declared{}, spec_built(builds), M.Off{}, M.NoFourierBridge{}}, M.Plan{M.Declared{}, M.Off{}, M.On{}, M.Built{}}, M.Plan{M.Declared{}, M.On{}, M.Off{}, M.Built{}}, M.Plan{M.Declared{}, M.Off{}, M.Off{}, M.NamesNone{}}, M.Plan{M.Default{}, M.Off{}, M.Off{}, M.NamesNone{}}, M.Plan{M.Default{}, M.Off{}, M.Off{}, M.NoFourierBridge{}}] : List<M.Out>}

# bridge_only, registered with no block module (builds_block False), builds identity
# blocks and the bridge attention on the complex seam at two or more complex coils.
law bridge_only_builds_no_block:
  for +real: Bool
  for +bott: Bool
  for +pure: Bool
  for +cc: Bool
  {[M.decide(M.Says{M.Name{M.BridgeOnly{}, real, True{}, True{}, bott, False{}}}, M.ComplexUnet{}, pure, cc, M.Wide{}), M.decide(M.Says{M.Name{M.BridgeOnly{}, real, True{}, True{}, bott, False{}}}, M.Unet{}, False{}, True{}, M.Wide{})] == [M.Plan{M.Declared{}, M.Off{}, M.Off{}, M.Built{}}, M.Plan{M.Declared{}, M.Off{}, M.Off{}, M.Built{}}] : List<M.Out>}

# Where the bridge has fewer than two complex coils, or there is no Fourier bridge (outside
# a bridge, or unet under force_pure_kspace), bridge_only refuses on every backbone, since
# it would build no attention at all; any other attention below two complex coils is built
# and its bridge recorded as not built.
law bridge_only_without_bridge_refused:
  for +real: Bool
  for +bott: Bool
  for +builds: Bool
  for +pure: Bool
  for +cc: Bool
  for +wd: M.Width
  {[M.decide(M.Says{M.Name{M.BridgeOnly{}, real, True{}, True{}, bott, builds}}, M.ComplexUnet{}, pure, cc, M.Thin{}), M.decide(M.Says{M.Name{M.BridgeOnly{}, real, True{}, True{}, bott, builds}}, M.ComplexUnet{}, pure, cc, M.Outside{}), M.decide(M.Says{M.Name{M.BridgeOnly{}, real, True{}, True{}, bott, builds}}, M.OtherBackbone{}, pure, cc, M.Thin{}), M.decide(M.Says{M.Name{M.BridgeOnly{}, real, True{}, True{}, bott, builds}}, M.OtherBackbone{}, pure, cc, M.Outside{}), M.decide(M.Says{M.Name{M.BridgeOnly{}, real, True{}, True{}, bott, builds}}, M.Unet{}, True{}, cc, wd), M.decide(M.Says{M.Name{M.Plain{}, real, True{}, True{}, bott, builds}}, M.ComplexUnet{}, pure, cc, M.Thin{})] == [M.Refused{M.BridgeNeedsCoils{}}, M.Refused{M.BridgeAbsent{}}, M.Refused{M.BridgeNeedsCoils{}}, M.Refused{M.BridgeAbsent{}}, M.Refused{M.BridgeAbsent{}}, M.Plan{M.Declared{}, spec_built(builds), M.Off{}, M.Narrow{}}] : List<M.Out>}

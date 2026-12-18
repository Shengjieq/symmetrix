"""Embed default-configured LSC checkpoints into the exported LSC family.

MACE-SCF's ``LocalSplitCharges`` (``LocalSymmetricCharges`` in mace-tools) is
often trained with its defaults: scalar hidden features (``128x0e``), charges
only (``atomic_multipoles_max_l=0``), ``NoFieldSymmetricPredictionSourceBlock``
transfers and, through MACE's argument parser, polarizability readouts. Each of
these is an exact special case of the family the LSC evaluators implement:

* scalar hidden features are ``128x0e+128x1o`` features whose vector block is
  never populated (all maps into or out of it are zero);
* a charge-only density is a charge/dipole density with zero dipole readout;
* a NoField transfer is an oxidation-dependent transfer whose oxidation
  conditioning is the identity; with scalar features only its ``0e x Y0 -> 0e``
  path reaches the scalar transfer readout;
* polarizability readouts do not enter the energy, forces or charges.

``promote_lsc_variant`` rebuilds such a checkpoint in the exported form, copying
effective weights (e3nn path normalizations are rescaled explicitly), so the
promoted model reproduces the original energies, forces, stresses and charges
to floating-point round-off. The non-linear final readout is left unchanged.
"""

import copy

import torch

with torch.serialization.safe_globals([slice]):
    from e3nn import nn as e3nn_nn
    from e3nn import o3

LSC_MODEL_TYPES = ("LocalSplitCharges", "LocalSymmetricCharges")
HIDDEN = o3.Irreps("128x0e+128x1o")


def needs_promotion(model):
    source = model.lr_source_maps[0]
    return (
        o3.Irreps(model.hidden_irreps) == o3.Irreps("128x0e")
        or o3.Irreps(model.charges_irreps) == o3.Irreps("1x0e")
        or type(source).__name__ == "NoFieldSymmetricPredictionSourceBlock"
        or hasattr(model, "polarizability_readouts")
    )


def _require(condition, message):
    if not condition:
        raise NotImplementedError(
            f"Unsupported LSC checkpoint for promotion: {message}"
        )


def _linear_views(lin):
    views = {}
    for _, ins, view in lin.weight_views(yield_instruction=True):
        key = (str(lin.irreps_in[ins.i_in].ir), str(lin.irreps_out[ins.i_out].ir))
        _require(key not in views, f"ambiguous linear block {key}")
        views[key] = (view, ins.path_weight)
    return views


def _copy_linear(src, dst):
    """Copy effective weights; destination blocks without a source stay zero."""
    dst.weight.zero_()
    target = _linear_views(dst)
    for key, (view, weight) in _linear_views(src).items():
        dview, dweight = target[key]
        dview[: view.shape[0], : view.shape[1]] = view * (weight / dweight)
    if getattr(src, "bias", None) is not None and src.bias.numel():
        dst.bias.copy_(src.bias)


def _copy_radial_net(src, dst, columns):
    """Copy hidden layers; place selected final-layer columns, others zero."""
    s, d = list(src.children()), list(dst.children())
    _require(len(s) == len(d), "radial network depth differs")
    for a, b in zip(s[:-1], d[:-1]):
        b.weight.copy_(a.weight)
    d[-1].weight.zero_()
    for src_cols, dst_cols, scale in columns:
        d[-1].weight[:, dst_cols] = s[-1].weight[:, src_cols] * scale


def _paths(tp):
    """(in1 irrep, in2 irrep, out irrep) -> (weight slice, output block, path weight)."""
    paths, offset = {}, 0
    for ins in tp.instructions:
        count = 1
        for n in ins.path_shape:
            count *= n
        key = (
            str(tp.irreps_in1[ins.i_in1].ir),
            str(tp.irreps_in2[ins.i_in2].ir),
            str(tp.irreps_out[ins.i_out].ir),
        )
        _require(key not in paths, f"repeated tensor-product path {key}")
        paths[key] = (slice(offset, offset + count), ins.i_out, ins.path_weight)
        offset += count
    return paths


def _copy_interaction(src, dst):
    _copy_linear(src.linear_up, dst.linear_up)
    sp, dp = _paths(src.conv_tp), _paths(dst.conv_tp)
    _copy_radial_net(
        src.conv_tp_weights,
        dst.conv_tp_weights,
        [(w, dp[k][0], pw / dp[k][2]) for k, (w, _, pw) in sp.items()],
    )
    # interaction.linear reads one input block per convolution path.
    for block in (src, dst):
        _require(
            len(block.linear.irreps_in) == len(block.conv_tp.irreps_out),
            "interaction linear must read unsimplified convolution outputs",
        )
    block_of = {out: key for key, (_, out, _) in sp.items()}
    dst_block = {key: out for key, (_, out, _) in dp.items()}
    dst_views = {
        (ins.i_in, ins.i_out): (view, ins.path_weight)
        for _, ins, view in dst.linear.weight_views(yield_instruction=True)
    }
    dst.linear.weight.zero_()
    for _, ins, view in src.linear.weight_views(yield_instruction=True):
        irrep = src.linear.irreps_out[ins.i_out].ir
        outputs = [i for i, (_, ir) in enumerate(dst.linear.irreps_out) if ir == irrep]
        _require(len(outputs) == 1, "interaction target irreps must be unique")
        dview, dweight = dst_views[(dst_block[block_of[ins.i_in]], outputs[0])]
        dview.copy_(view * (ins.path_weight / dweight))
    # Residual: FullyConnectedTensorProduct(features, species one-hot).
    skip = {
        (
            str(src.skip_tp.irreps_in1[i.i_in1].ir),
            str(src.skip_tp.irreps_out[i.i_out].ir),
        ): (v, i.path_weight)
        for _, i, v in src.skip_tp.weight_views(yield_instruction=True)
    }
    dst.skip_tp.weight.zero_()
    for _, i, v in dst.skip_tp.weight_views(yield_instruction=True):
        key = (
            str(dst.skip_tp.irreps_in1[i.i_in1].ir),
            str(dst.skip_tp.irreps_out[i.i_out].ir),
        )
        if key in skip:
            view, weight = skip[key]
            v.copy_(view * (weight / i.path_weight))


def _identity_oxidation(source):
    """Oxidation conditioning embedding e_0 and unit channelwise modulation."""
    source.oxidation_state_linear.weight.zero_()
    source.oxidation_state_linear.bias.zero_()
    source.oxidation_state_linear.bias[0] = 1.0
    tp = source.oxidation_state_tp
    tp.weight.zero_()
    for _, _, view in tp.weight_views(yield_instruction=True):
        view[:, 0] = 1.0
    x = torch.ones(1, tp.irreps_in1.dim, dtype=tp.weight.dtype)
    y = torch.zeros(1, tp.irreps_in2.dim, dtype=tp.weight.dtype)
    y[:, 0] = 1.0
    gain = tp(x, y)[0]
    for _, ins, view in tp.weight_views(yield_instruction=True):
        block = tp.irreps_out.slices()[ins.i_out]
        view[:, 0] = 1.0 / gain[block][:: tp.irreps_out[ins.i_out].ir.dim]


def _copy_source(src, dst, max_l):
    kind = type(src).__name__
    if kind == "OxidationDependentSymmetricPredictionSourceBlock":
        # Already the exported block; only its multipole readout may differ.
        _require(
            o3.Irreps(src.linear1.irreps_in) == HIDDEN,
            "oxidation-dependent sources must already have vector features",
        )
        state = {
            k: v
            for k, v in src.state_dict().items()
            if not k.startswith("multipole_block.")
        }
        dst.load_state_dict(state, strict=False)
        if max_l == 1:
            dst.multipole_block.load_state_dict(src.multipole_block.state_dict())
        else:
            dst.multipole_block.linear.weight.zero_()
        return
    _require(
        kind == "NoFieldSymmetricPredictionSourceBlock", f"unknown charge source {kind}"
    )
    _require(
        o3.Irreps(src.linear1.irreps_in) == o3.Irreps("128x0e"),
        "NoField sources are promoted only for scalar hidden features",
    )
    dst.multipole_block.linear.weight.zero_()  # charge-only density: no dipoles
    _copy_linear(src.linear1, dst.linear1)
    _copy_linear(src.linear2, dst.linear2)
    _identity_oxidation(dst)
    # The transfer readout reads only scalar convolution outputs; with scalar
    # source features those come from the 0e x Y0 path alone.
    key = ("0e", "0e", "0e")
    sp, dp = _paths(src.conv_tp), _paths(dst.conv_tp)
    widths = list(src.conv_tp_weights.hs[:-1]) + [dst.conv_tp.weight_numel]
    radial = e3nn_nn.FullyConnectedNet(widths, torch.nn.functional.silu).to(
        dst.linear1.weight.dtype
    )
    _copy_radial_net(
        src.conv_tp_weights, radial, [(sp[key][0], dp[key][0], sp[key][2] / dp[key][2])]
    )
    dst.conv_tp_weights = radial
    dst.linear.weight.zero_()
    (view, weight), (dview, dweight) = (
        _linear_views(src.linear)[("0e", "0e")],
        _linear_views(dst.linear)[("0e", "0e")],
    )
    dview[: view.shape[0]] = view * (weight / dweight)


@torch.no_grad()
def promote_lsc_variant(model):
    """Return an exported-family LSC model equivalent to ``model``."""
    _require(
        type(model).__name__ in LSC_MODEL_TYPES, f"model type {type(model).__name__}"
    )
    _require(len(model.interactions) == 2, "two interactions are required")
    _require(
        o3.Irreps(model.hidden_irreps) in (o3.Irreps("128x0e"), HIDDEN),
        "hidden irreps must be 128x0e or 128x0e+128x1o",
    )
    _require(
        o3.Irreps(model.charges_irreps) in (o3.Irreps("1x0e"), o3.Irreps("1x0e+1x1o")),
        "atomic multipoles must have l_max 0 or 1",
    )
    _require(
        o3.Irreps(model.hidden_irreps) == HIDDEN
        or o3.Irreps(model.charges_irreps) == o3.Irreps("1x0e"),
        "dipoles of scalar-feature models cannot be represented",
    )
    first, energy = model.interactions[0], model.coulomb_energy
    final = model.readouts[1]
    nonlinear = type(final).__name__ == "NonLinearReadoutBlock"
    dtype = next(model.parameters()).dtype
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        promoted = type(model)(
            r_max=float(model.r_max),
            num_bessel=model.radial_embedding.out_dim,
            num_polynomial_cutoff=int(model.radial_embedding.cutoff_fn.p),
            max_ell=model.spherical_harmonics._lmax,
            interaction_cls=type(model.interactions[1]),
            interaction_cls_first=type(first),
            num_interactions=2,
            num_elements=len(model.atomic_numbers),
            hidden_irreps=HIDDEN,
            MLP_irreps=final.linear_1.irreps_out if nonlinear else o3.Irreps("16x0e"),
            atomic_energies=model.atomic_energies_fn.atomic_energies.detach()
            .cpu()
            .numpy(),
            avg_num_neighbors=float(first.avg_num_neighbors),
            atomic_numbers=[int(z) for z in model.atomic_numbers],
            correlation=model.products[0]
            .symmetric_contractions.contractions[0]
            .correlation,
            formal_charges_from_data=type(model.formal_charges).__name__
            == "PerAtomFormalChargesBlock",
            gate=torch.nn.functional.silu,
            radial_MLP=list(first.conv_tp_weights.hs[1:-1]),
            atomic_formal_charges=model.formal_charges.formal_charges.detach()
            .cpu()
            .numpy(),
            atomic_multipoles_max_l=1,
            atomic_multipoles_smearing_width=float(energy.density_smearing_width),
            include_electrostatic_self_interaction=bool(
                energy.include_self_interaction
            ),
            static_bond_transfer_block="OxidationDependentSymmetricPredictionSourceBlock",
            oxidation_state_mixer=type(model.oxidation_state_mixer).__name__,
            oxidation_state_range=tuple(
                model.oxidation_state_mixer.ox_embedding.oxidation_state_range.tolist()
            )
            if hasattr(model.oxidation_state_mixer, "ox_embedding")
            else (-4.0, 4.0),
            heads=list(model.heads),
            compute_polarizability=False,
            use_linear_final_readout=not nonlinear,
        )
    finally:
        torch.set_default_dtype(previous)
    promoted = promoted.to(dtype)
    for name in (
        "node_embedding",
        "radial_embedding",
        "atomic_energies_fn",
        "oxidation_state_mixer",
        "formal_charges",
    ):
        getattr(promoted, name).load_state_dict(getattr(model, name).state_dict())
    promoted.kspace_cutoff.copy_(model.kspace_cutoff)
    for attribute in ("kspace_cutoff", "include_pbc_corrections", "pbc_handling"):
        if hasattr(energy, attribute):
            setattr(
                promoted.coulomb_energy,
                attribute,
                copy.deepcopy(getattr(energy, attribute)),
            )
    for t in range(2):
        promoted.interactions[t].avg_num_neighbors = model.interactions[
            t
        ].avg_num_neighbors
        _copy_interaction(model.interactions[t], promoted.interactions[t])
        src, dst = (
            model.products[t].symmetric_contractions,
            promoted.products[t].symmetric_contractions,
        )
        for i, contraction in enumerate(dst.contractions):
            if i < len(src.contractions):
                contraction.load_state_dict(src.contractions[i].state_dict())
            else:
                for p in contraction.parameters():
                    p.zero_()
        _copy_linear(model.products[t].linear, promoted.products[t].linear)
        _copy_source(
            model.lr_source_maps[t],
            promoted.lr_source_maps[t],
            o3.Irreps(model.charges_irreps).lmax,
        )
    _copy_linear(model.readouts[0].linear, promoted.readouts[0].linear)
    if nonlinear:
        _copy_linear(final.linear_1, promoted.readouts[1].linear_1)
        _copy_linear(final.linear_2, promoted.readouts[1].linear_2)
        promoted.readouts[1].non_linearity = copy.deepcopy(final.non_linearity)
    else:
        _copy_linear(final.linear, promoted.readouts[1].linear)
    return promoted.eval()

"""
# Ising amplitude-distribution observables

This file studies the normalized single-layer wavefunction distributions

```math
q(s) = \\frac{\\psi_{\\mathrm{GS}}(s)}{\\sum_{s'}\\psi_{\\mathrm{GS}}(s')},
\\qquad
q_H(s) =
\\frac{(H^{\\otimes N}\\psi_{\\mathrm{GS}})(s)}
     {\\sum_{s'}(H^{\\otimes N}\\psi_{\\mathrm{GS}})(s')}.
```

The amplitudes must be real and sign-free. All unobserved sites are contracted
with the all-ones vector, rather than with a bra layer. The distributions are
kept as MPS objects; no vector of size `2^N` is constructed.

## Complete N=64 critical-Ising workflow

```julia
using MIE
using Random

N = 64
LA = 2
LC = 2
LBs = collect(2:2:30)
nsample = 10_000

# H_Ising = -sum_i X_i X_{i+1} - h sum_i Z_i, with h=1 critical.
states = ising_amplitude_distributions(
    N;
    h = 1.0,
    bc = "PBC",
    maxbd = 400,
    maxsweep = 30,
    mincutoff = 1e-10,
    verbose = 1,
)

M = states.amplitude_mps       # q(s) proportional to psi_GS(s)
MH = states.hadamard_mps       # q_H(s) proportional to (H^N psi_GS)(s)

# Two-point Z correlators from a fixed reference site.
corr = amplitude_zz_correlator(M; reference = 1)
corr_H = amplitude_zz_correlator(MH; reference = 1)

# corr.raw[x+1]       = <Z_1 Z_{1+x}>
# corr.connected[x+1] = <Z_1 Z_{1+x}> - <Z_1><Z_{1+x}>
# Fit the connected correlator against the periodic chord distance
# d(x) = (N/pi) sin(pi*x/N).

# Contiguous geometry A-B-C-Rest. A single sampled trajectory through the
# largest B is reused for every shorter LB in LBs.
scan = amplitude_CMI_contiguous_scan(
    M,
    LA,
    LBs,
    LC;
    nsample,
    rng = MersenneTwister(1234),
)

scan_H = amplitude_CMI_contiguous_scan(
    MH,
    LA,
    LBs,
    LC;
    nsample,
    rng = MersenneTwister(1235),
)

# scan.means and scan.standard_errors contain I(A:C|B) and its Monte Carlo
# standard error for each entry of scan.LBs.

# Plot CMI versus the periodic conformal cross ratio on log-log axes.
# Dashed fits and their slopes are placed in the legend. Both PNG and PDF
# files are written when output_prefix is supplied.
fit = plot_amplitude_cmi_cross_ratio(
    (scan, scan_H);
    N,
    labels = ["Ising GS amplitude", "Hadamard amplitude"],
    fit_LB_max = 20,
    output_prefix = "amplitude_cmi_cross_ratio_n64",
)

println("Cross-ratio slopes: ", fit.slopes)
```

For a single separation, use

```julia
result = amplitude_CMI_contiguous(M, LA, LB, LC; nsample = 10_000)
println(result.mean, " +/- ", result.standard_error)
```

The CMI uses natural logarithms and is therefore reported in nats.
"""

using LinearAlgebra
using Plots
using Printf
using Random

function _orient_positive_amplitude_normalization!(M::myMPS; atol::Real = 1e-10)
    normalization = amplitude_zz_correlator(M).normalization
    scale = max(abs(real(normalization)), 1.0)
    abs(imag(normalization)) <= atol * scale ||
        error("The amplitude normalization is not real: $normalization")
    if real(normalization) < 0
        M[1] .*= -1
        normalization = -normalization
    end
    real(normalization) > 0 ||
        error("The amplitude distribution has zero normalization")
    return M
end

"""
    hadamard_rotate_amplitude_mps(M; orient_sign=true)

Apply a normalized Hadamard matrix to every physical leg of `M`. The input is
copied. If `orient_sign` is true, the arbitrary global MPS sign is chosen so
that `sum_s psi_H(s)` is positive.
"""
function hadamard_rotate_amplitude_mps(
    M::myMPS;
    orient_sign::Bool = true,
    atol::Real = 1e-10,
)
    H = [1.0 1.0; 1.0 -1.0] / sqrt(2)
    MH = apply_onsite_unitary!(copy(M), H, collect(1:length(M)))
    return orient_sign ? _orient_positive_amplitude_normalization!(MH; atol) : MH
end

"""
    ising_amplitude_distributions(N=64; h=1.0, bc="PBC", ...)

Compute the transverse-field Ising ground state by DMRG and return MPS
representations of the two normalized single-layer amplitude distributions

    q(s)   = psi(s) / sum_s psi(s),
    q_H(s) = (H^N psi)(s) / sum_s (H^N psi)(s).

The distributions remain implicit as MPS objects; no exponentially large
probability vector is formed. The returned fields are `ground_state`,
`amplitude_mps`, and `hadamard_mps`.
"""
function ising_amplitude_distributions(
    N::Int = 64;
    h::Float64 = 1.0,
    bc::String = "PBC",
    maxbd::Int = 400,
    maxsweep::Int = 30,
    mincutoff::Float64 = 1e-10,
    verbose::Int = 1,
    atol::Real = 1e-10,
)
    psi = get_Ising_ground_state(
        N,
        h,
        bc;
        maxbd,
        maxsweep,
        mincutoff,
        verbose,
    )
    M = MPS_to_myMPS(psi; dir = "r")
    _orient_positive_amplitude_normalization!(M; atol)
    MH = hadamard_rotate_amplitude_mps(M; orient_sign = true, atol)
    return (; ground_state = psi, amplitude_mps = M, hadamard_mps = MH)
end

"""
    amplitude_zz_correlator(M; reference=1)

Compute one- and two-point Z correlators for the normalized single-layer
amplitude distribution

    q(s) = psi(s) / sum_s psi(s).

Unobserved physical indices are contracted with the all-ones vector.
"""
function amplitude_zz_correlator(M::myMPS; reference::Int = 1)
    N = length(M)
    1 <= reference <= N || throw(ArgumentError("reference must lie in 1:$N"))
    phys_dim(M) == 2 ||
        throw(ArgumentError("Z correlators require physical dimension 2"))

    T = promote_type(map(eltype, M.TensorList)...)
    transfer = Vector{Matrix{T}}(undef, N)
    ztransfer = Vector{Matrix{T}}(undef, N)
    for i in 1:N
        transfer[i] =
            Matrix(@view(M[i][:, 1, :])) + Matrix(@view(M[i][:, 2, :]))
        ztransfer[i] =
            Matrix(@view(M[i][:, 1, :])) - Matrix(@view(M[i][:, 2, :]))
    end

    right = Vector{Vector{T}}(undef, N + 1)
    right[N + 1] = ones(T, size(transfer[N], 2))
    for i in N:-1:1
        right[i] = transfer[i] * right[i + 1]
    end

    left = Vector{Vector{T}}(undef, N + 1)
    left[1] = ones(T, size(transfer[1], 1))
    for i in 1:N
        left[i + 1] = vec(transpose(left[i]) * transfer[i])
    end

    normalization = sum(left[1] .* right[1])
    iszero(normalization) &&
        error("The amplitude distribution has zero normalization")

    one_point = Vector{T}(undef, N)
    for i in 1:N
        one_point[i] =
            sum(left[i] .* (ztransfer[i] * right[i + 1])) / normalization
    end

    sites = collect(reference:N)
    separation = sites .- reference
    raw = Vector{T}(undef, length(sites))
    connected = Vector{T}(undef, length(sites))
    raw[1] = one(T)
    connected[1] = one(T) - one_point[reference]^2

    propagated = vec(transpose(left[reference]) * ztransfer[reference])
    for (k, site) in enumerate(reference + 1:N)
        raw[k + 1] =
            sum(propagated .* (ztransfer[site] * right[site + 1])) /
            normalization
        connected[k + 1] =
            raw[k + 1] - one_point[reference] * one_point[site]
        propagated = vec(transpose(propagated) * transfer[site])
    end

    return (;
        reference,
        sites,
        separation,
        raw,
        connected,
        one_point,
        normalization,
    )
end

function _amplitude_transfer_matrices(M::myMPS)
    T = promote_type(map(eltype, M.TensorList)...)
    transfers = Vector{Matrix{T}}(undef, length(M))
    for i in 1:length(M)
        transfers[i] = dropdims(sum(M[i], dims = 2), dims = 2)
    end
    return transfers
end

function _amplitude_right_environments(M::myMPS, transfers)
    N = length(M)
    T = eltype(transfers[1])
    right = Vector{Vector{T}}(undef, N + 1)
    right[N + 1] = ones(T, size(transfers[N], 2))
    for i in N:-1:1
        right[i] = transfers[i] * right[i + 1]
    end
    return right
end

function _amplitude_left_open_block(M::myMPS, last_site::Int)
    T = promote_type(map(eltype, M.TensorList)...)
    block = ones(T, 1, size(M[1], 1))
    for i in 1:last_site
        _, d, right_dim = size(M[i])
        old_configs = size(block, 1)
        next_block = zeros(T, old_configs * d, right_dim)
        for s in 1:d
            next_block[s:d:end, :] .= block * Matrix(@view M[i][:, s, :])
        end
        block = next_block
    end
    return block
end

function _amplitude_right_open_block(
    M::myMPS,
    first_site::Int,
    last_site::Int,
    right_tail::AbstractVector,
)
    T = promote_type(map(eltype, M.TensorList)...)
    block = reshape(T.(right_tail), :, 1)
    for i in last_site:-1:first_site
        left_dim, d, _ = size(M[i])
        old_configs = size(block, 2)
        next_block = zeros(T, left_dim, d * old_configs)
        for s in 1:d
            cols = (s - 1) * old_configs + 1:s * old_configs
            next_block[:, cols] .= Matrix(@view M[i][:, s, :]) * block
        end
        block = next_block
    end
    return block
end

function _real_nonnegative_weights(values; atol::Real, context::AbstractString)
    scale = maximum(abs, values)
    scale = iszero(scale) ? 1.0 : scale
    weights = Vector{Float64}(undef, length(values))
    for i in eachindex(values)
        value = values[i]
        abs(imag(value)) <= atol * scale ||
            error("$context produced a non-real weight $value")
        weight = Float64(real(value))
        weight >= -atol * scale ||
            error("$context produced a negative weight $weight; the amplitude distribution is not sign-free")
        weights[i] = max(weight, 0.0)
    end
    return weights
end

function _normalize_amplitude_table(table; atol::Real)
    weights = _real_nonnegative_weights(
        vec(table);
        atol,
        context = "The conditional A-C contraction",
    )
    total = sum(weights)
    maximum(weights) > 0 && total > atol * maximum(weights) ||
        error("The sampled B outcome has zero conditional A-C weight")
    return reshape(weights ./ total, size(table))
end

function _amplitude_contiguous_workspace(M::myMPS, LA::Int, LB::Int, LC::Int)
    N = length(M)
    LA >= 1 || throw(ArgumentError("LA must be positive"))
    LB >= 0 || throw(ArgumentError("LB must be nonnegative"))
    LC >= 1 || throw(ArgumentError("LC must be positive"))
    LA + LB + LC <= N ||
        throw(ArgumentError("LA + LB + LC must not exceed the MPS length"))
    size(M[1], 1) == 1 || throw(ArgumentError("The MPS must have an open left boundary"))
    size(M[N], 3) == 1 || throw(ArgumentError("The MPS must have an open right boundary"))

    transfers = _amplitude_transfer_matrices(M)
    right = _amplitude_right_environments(M, transfers)
    first_B = LA + 1
    last_B = LA + LB
    first_C = last_B + 1
    last_C = last_B + LC
    left_open = _amplitude_left_open_block(M, LA)
    right_open = _amplitude_right_open_block(M, first_C, last_C, right[last_C + 1])
    sampling_left = vec(sum(left_open, dims = 1))
    B_tensors = [
        [Matrix(@view M[site][:, s, :]) for s in axes(M[site], 2)]
        for site in first_B:last_B
    ]
    projected_right = [
        [tensor * right[site + 1] for tensor in B_tensors[k]]
        for (k, site) in enumerate(first_B:last_B)
    ]
    sampling_context = [
        "Sampling B at site $site" for site in first_B:last_B
    ]

    return (;
        first_B,
        last_B,
        left_open,
        right_open,
        right,
        sampling_left,
        B_tensors,
        projected_right,
        sampling_context,
    )
end

function _amplitude_contiguous_scratch(workspace)
    T = eltype(workspace.left_open)
    left_messages = Vector{Vector{T}}(undef, length(workspace.B_tensors) + 1)
    open_blocks = Vector{Matrix{T}}(undef, length(workspace.B_tensors) + 1)
    left_messages[1] = similar(workspace.sampling_left)
    open_blocks[1] = similar(workspace.left_open)
    for k in eachindex(workspace.B_tensors)
        right_dim = size(workspace.B_tensors[k][1], 2)
        left_messages[k + 1] = zeros(T, right_dim)
        open_blocks[k + 1] = zeros(T, size(workspace.left_open, 1), right_dim)
    end
    table = zeros(T, size(workspace.left_open, 1), size(workspace.right_open, 2))
    row_sums = zeros(Float64, size(table, 1))
    column_sums = zeros(Float64, size(table, 2))
    local_dimension =
        isempty(workspace.B_tensors) ? 0 : length(workspace.B_tensors[1])
    outcome_values = zeros(T, local_dimension)
    outcome_weights = zeros(Float64, local_dimension)
    return (;
        left_messages,
        open_blocks,
        table,
        row_sums,
        column_sums,
        outcome_values,
        outcome_weights,
    )
end

function _rescale_message!(message)
    scale = maximum(abs, message)
    scale > 0 || error("The sampled B prefix has zero amplitude weight")
    message ./= scale
    return message
end

function _bilinear_sum(left, right)
    value = zero(promote_type(eltype(left), eltype(right)))
    @inbounds @simd for i in eachindex(left, right)
        value += left[i] * right[i]
    end
    return value
end

function _prepare_outcome_weights!(
    values,
    weights;
    atol::Real,
    context::AbstractString,
)
    scale = maximum(abs, values)
    scale > 0 || error("$context produced only zero weights")
    total = 0.0
    @inbounds for s in eachindex(values)
        value = values[s]
        abs(imag(value)) <= atol * scale ||
            error("$context produced a non-real weight $value")
        weight = Float64(real(value))
        weight >= -atol * scale ||
            error("$context produced a negative weight $weight")
        weight = max(weight, 0.0)
        weights[s] = weight
        total += weight
    end
    total > 0 || error("$context produced only zero weights")
    return total
end

function _mutual_information_from_weights!(
    table,
    row_sums::Vector{Float64},
    column_sums::Vector{Float64};
    atol::Real,
)
    fill!(row_sums, 0.0)
    fill!(column_sums, 0.0)
    scale = maximum(abs, table)
    scale > 0 || error("The sampled B outcome has zero conditional A-C weight")
    total = 0.0
    for c in axes(table, 2), a in axes(table, 1)
        value = table[a, c]
        abs(imag(value)) <= atol * scale ||
            error("The conditional A-C contraction produced a non-real weight $value")
        weight = Float64(real(value))
        weight >= -atol * scale ||
            error("The conditional A-C contraction produced a negative weight $weight")
        weight = max(weight, 0.0)
        row_sums[a] += weight
        column_sums[c] += weight
        total += weight
    end
    total > 0 || error("The sampled B outcome has zero conditional A-C weight")

    information = 0.0
    for c in axes(table, 2), a in axes(table, 1)
        weight = max(Float64(real(table[a, c])), 0.0)
        if weight > 0
            information +=
                (weight / total) *
                log(weight * total / (row_sums[a] * column_sums[c]))
        end
    end
    return information
end

function _sample_amplitude_contiguous_mi!(
    workspace,
    scratch;
    rng::AbstractRNG,
    atol::Real,
)
    copyto!(scratch.left_messages[1], workspace.sampling_left)
    copyto!(scratch.open_blocks[1], workspace.left_open)

    for k in eachindex(workspace.B_tensors)
        left_message = scratch.left_messages[k]
        projected = workspace.projected_right[k]
        @inbounds for s in eachindex(projected)
            scratch.outcome_values[s] =
                _bilinear_sum(left_message, projected[s])
        end
        total = _prepare_outcome_weights!(
            scratch.outcome_values,
            scratch.outcome_weights;
            atol,
            context = workspace.sampling_context[k],
        )
        threshold = rand(rng) * total
        cumulative = 0.0
        outcome = length(scratch.outcome_weights)
        @inbounds for s in eachindex(scratch.outcome_weights)
            cumulative += scratch.outcome_weights[s]
            if threshold <= cumulative
                outcome = s
                break
            end
        end

        tensor = workspace.B_tensors[k][outcome]
        mul!(scratch.left_messages[k + 1], transpose(tensor), left_message)
        _rescale_message!(scratch.left_messages[k + 1])
        mul!(scratch.open_blocks[k + 1], scratch.open_blocks[k], tensor)
        _rescale_message!(scratch.open_blocks[k + 1])
    end

    mul!(scratch.table, scratch.open_blocks[end], workspace.right_open)
    return _mutual_information_from_weights!(
        scratch.table,
        scratch.row_sums,
        scratch.column_sums;
        atol,
    )
end

function _amplitude_contiguous_scan_workspace(
    M::myMPS,
    LA::Int,
    LBs::AbstractVector{<:Integer},
    LC::Int,
)
    isempty(LBs) && throw(ArgumentError("LBs must not be empty"))
    ordered_LBs = sort(unique(Int.(LBs)))
    first(ordered_LBs) >= 1 ||
        throw(ArgumentError("Every scanned LB must be positive"))
    workspace = _amplitude_contiguous_workspace(M, LA, last(ordered_LBs), LC)
    right_open = Vector{typeof(workspace.right_open)}(undef, length(ordered_LBs))
    checkpoint = zeros(Int, last(ordered_LBs))
    for (slot, LB) in enumerate(ordered_LBs)
        first_C = LA + LB + 1
        last_C = LA + LB + LC
        right_open[slot] = _amplitude_right_open_block(
            M,
            first_C,
            last_C,
            workspace.right[last_C + 1],
        )
        checkpoint[LB] = slot
    end
    return (; workspace, ordered_LBs, right_open, checkpoint)
end

function _sample_amplitude_contiguous_scan!(
    sample_values::AbstractVector{Float64},
    scan_workspace,
    scratch;
    rng::AbstractRNG,
    atol::Real,
)
    workspace = scan_workspace.workspace
    copyto!(scratch.left_messages[1], workspace.sampling_left)
    copyto!(scratch.open_blocks[1], workspace.left_open)

    for k in eachindex(workspace.B_tensors)
        left_message = scratch.left_messages[k]
        projected = workspace.projected_right[k]
        @inbounds for s in eachindex(projected)
            scratch.outcome_values[s] =
                _bilinear_sum(left_message, projected[s])
        end
        total = _prepare_outcome_weights!(
            scratch.outcome_values,
            scratch.outcome_weights;
            atol,
            context = workspace.sampling_context[k],
        )
        threshold = rand(rng) * total
        cumulative = 0.0
        outcome = length(scratch.outcome_weights)
        @inbounds for s in eachindex(scratch.outcome_weights)
            cumulative += scratch.outcome_weights[s]
            if threshold <= cumulative
                outcome = s
                break
            end
        end

        tensor = workspace.B_tensors[k][outcome]
        mul!(scratch.left_messages[k + 1], transpose(tensor), left_message)
        _rescale_message!(scratch.left_messages[k + 1])
        mul!(scratch.open_blocks[k + 1], scratch.open_blocks[k], tensor)
        _rescale_message!(scratch.open_blocks[k + 1])

        slot = scan_workspace.checkpoint[k]
        if slot > 0
            mul!(
                scratch.table,
                scratch.open_blocks[k + 1],
                scan_workspace.right_open[slot],
            )
            sample_values[slot] = _mutual_information_from_weights!(
                scratch.table,
                scratch.row_sums,
                scratch.column_sums;
                atol,
            )
        end
    end
    return sample_values
end

function _classical_mutual_information(probability::AbstractMatrix)
    pA = vec(sum(probability, dims = 2))
    pC = vec(sum(probability, dims = 1))
    information = 0.0
    for c in axes(probability, 2), a in axes(probability, 1)
        p = probability[a, c]
        if p > 0
            information += p * log(p / (pA[a] * pC[c]))
        end
    end
    return information
end

"""
    amplitude_conditional_ac_contiguous(M, outcomes, LA, LB, LC; atol=1e-10)

Contract the conditional table `q(a,c | b)` for the contiguous geometry
`A-B-C-Rest`, where `outcomes` contains the fixed local states on `B`.
The physical legs of `A` and `C` are kept open and all sites in `Rest` are
contracted with the all-ones vector.
"""
function amplitude_conditional_ac_contiguous(
    M::myMPS,
    outcomes::AbstractVector{<:Integer},
    LA::Int,
    LB::Int,
    LC::Int;
    atol::Real = 1e-10,
)
    length(outcomes) == LB ||
        throw(ArgumentError("The number of B outcomes must equal LB"))
    workspace = _amplitude_contiguous_workspace(M, LA, LB, LC)
    conditioned_A = copy(workspace.left_open)
    for (outcome, site) in zip(outcomes, workspace.first_B:workspace.last_B)
        outcome in axes(M[site], 2) ||
            throw(ArgumentError("Invalid local outcome $outcome at site $site"))
        conditioned_A *= Matrix(@view M[site][:, outcome, :])
    end
    return _normalize_amplitude_table(conditioned_A * workspace.right_open; atol)
end

"""
    amplitude_CMI_contiguous(M, LA, LB, LC; nsample=10_000, rng=Random.default_rng())

Estimate the classical conditional mutual information of the normalized
amplitude distribution `q(s) = psi(s) / sum_s psi(s)` for the contiguous
geometry `A-B-C-Rest`.

Each sample draws `b` from its single-layer amplitude marginal, contracts the
full conditional table `q(a,c | b)` with the `A` and `C` physical legs open,
and evaluates `I(A:C | b)`. The returned CMI is the sample mean.
"""
function amplitude_CMI_contiguous(
    M::myMPS,
    LA::Int,
    LB::Int,
    LC::Int;
    nsample::Int = 10_000,
    rng::AbstractRNG = Random.default_rng(),
    atol::Real = 1e-10,
)
    nsample >= 1 || throw(ArgumentError("nsample must be positive"))
    workspace = _amplitude_contiguous_workspace(M, LA, LB, LC)
    scratch = _amplitude_contiguous_scratch(workspace)
    samples = Vector{Float64}(undef, nsample)

    for sample in 1:nsample
        samples[sample] =
            _sample_amplitude_contiguous_mi!(workspace, scratch; rng, atol)
    end

    mean_CMI = sum(samples) / nsample
    variance =
        nsample == 1 ? 0.0 : sum(abs2, samples .- mean_CMI) / (nsample - 1)
    return (;
        samples,
        mean = mean_CMI,
        standard_deviation = sqrt(variance),
        standard_error = sqrt(variance / nsample),
        LA,
        LB,
        LC,
        nsample,
    )
end

"""
    amplitude_CMI_contiguous_scan(M, LA, LBs, LC; nsample=10_000)

Estimate contiguous amplitude-distribution CMI for several `LB` values in one
Monte Carlo sweep. A trajectory sampled through `maximum(LBs)` supplies the
correct marginal prefix for every shorter `LB`, so the expensive B sampling is
shared across all requested separations.
"""
function amplitude_CMI_contiguous_scan(
    M::myMPS,
    LA::Int,
    LBs::AbstractVector{<:Integer},
    LC::Int;
    nsample::Int = 10_000,
    rng::AbstractRNG = Random.default_rng(),
    atol::Real = 1e-10,
)
    nsample >= 1 || throw(ArgumentError("nsample must be positive"))
    scan_workspace = _amplitude_contiguous_scan_workspace(M, LA, LBs, LC)
    scratch = _amplitude_contiguous_scratch(scan_workspace.workspace)
    samples = Matrix{Float64}(undef, length(scan_workspace.ordered_LBs), nsample)

    for sample in 1:nsample
        _sample_amplitude_contiguous_scan!(
            @view(samples[:, sample]),
            scan_workspace,
            scratch;
            rng,
            atol,
        )
    end

    means = vec(sum(samples, dims = 2)) ./ nsample
    standard_deviations = zeros(Float64, length(means))
    if nsample > 1
        for i in eachindex(means)
            standard_deviations[i] =
                sqrt(sum(abs2, @view(samples[i, :]) .- means[i]) / (nsample - 1))
        end
    end
    return (;
        LBs = scan_workspace.ordered_LBs,
        samples,
        means,
        standard_deviations,
        standard_errors = standard_deviations ./ sqrt(nsample),
        LA,
        LC,
        nsample,
    )
end

amplitude_chord_length(length, system_size) =
    (system_size / pi) * sin(pi * length / system_size)

function amplitude_cmi_cross_ratios(LBs, LA, LC, system_size)
    return [
        amplitude_chord_length(LA, system_size) *
        amplitude_chord_length(LC, system_size) /
        (
            amplitude_chord_length(LA + LB, system_size) *
            amplitude_chord_length(LB + LC, system_size)
        )
        for LB in LBs
    ]
end

function _amplitude_power_law_fit(x, y, mask)
    design = hcat(ones(sum(mask)), log.(x[mask]))
    intercept, slope = design \ log.(y[mask])
    return exp(intercept), slope
end

"""
    plot_amplitude_cmi_cross_ratio(scans; N, labels, fit_LB_max=20,
                                   output_prefix=nothing)

Make a log-log plot of one or more results returned by
`amplitude_CMI_contiguous_scan`. Error bars are shown, and power-law slopes
from `CMI = a * eta^slope` are written in the legend.

Returns `(plot, slopes, cross_ratio)`. If `output_prefix` is supplied, both
PNG and PDF files are written.
"""
function plot_amplitude_cmi_cross_ratio(
    scans;
    N::Int,
    labels = ["Distribution $i" for i in eachindex(scans)],
    fit_LB_max::Int = 20,
    output_prefix::Union{Nothing, AbstractString} = nothing,
    title::AbstractString = "Amplitude-distribution CMI, N=$N",
)
    length(scans) == length(labels) ||
        throw(ArgumentError("There must be one label for each scan"))
    isempty(scans) && throw(ArgumentError("At least one scan is required"))

    reference_scan = first(scans)
    eta = amplitude_cmi_cross_ratios(
        reference_scan.LBs,
        reference_scan.LA,
        reference_scan.LC,
        N,
    )
    fit_mask = reference_scan.LBs .<= fit_LB_max
    any(fit_mask) || throw(ArgumentError("The fit window contains no points"))

    colors = [:royalblue, :darkorange, :seagreen, :purple, :firebrick]
    markers = [:circle, :diamond, :square, :utriangle, :hexagon]
    slopes = Float64[]
    order = sortperm(eta)
    fit_eta = 10 .^ range(
        log10(minimum(eta[fit_mask])),
        log10(maximum(eta[fit_mask])),
        length = 200,
    )

    figure = plot(
        xscale = :log10,
        yscale = :log10,
        xlabel = "Cross ratio eta",
        ylabel = "I(A:C|B)",
        title = title,
        legend = :topleft,
        grid = true,
        minorgrid = true,
        framestyle = :box,
        size = (760, 560),
        dpi = 200,
        left_margin = 5Plots.mm,
        bottom_margin = 4Plots.mm,
    )

    for i in eachindex(scans)
        scan = scans[i]
        scan.LBs == reference_scan.LBs ||
            throw(ArgumentError("All scans must use the same LBs"))
        prefactor, slope =
            _amplitude_power_law_fit(eta, scan.means, fit_mask)
        push!(slopes, slope)
        color = colors[mod1(i, length(colors))]
        marker = markers[mod1(i, length(markers))]

        plot!(
            figure,
            eta[order],
            scan.means[order];
            yerror = scan.standard_errors[order],
            marker,
            markersize = 5,
            markerstrokewidth = 0,
            linewidth = 0,
            color,
            label = labels[i],
        )
        plot!(
            figure,
            fit_eta,
            prefactor .* fit_eta .^ slope;
            color,
            linewidth = 2,
            linestyle = :dash,
            label = "$(labels[i]) fit: slope = $(@sprintf("%.3f", slope))",
        )
    end

    annotate!(
        figure,
        minimum(eta) * 1.08,
        maximum(first(scans).means) / 1.5,
        text("Fits use LB <= $fit_LB_max", 9, :left),
    )

    if !isnothing(output_prefix)
        savefig(figure, output_prefix * ".png")
        savefig(figure, output_prefix * ".pdf")
    end
    return (; plot = figure, slopes, cross_ratio = eta)
end

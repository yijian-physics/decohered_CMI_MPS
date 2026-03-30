using SparseArrays, KrylovKit, LinearAlgebra

function tfim_hamiltonian(N::Int, h::Float64)
    ## H = -XX - hZ, PBC
    ## basis ordering: spin 1 is the most significant bit
    dim = 2^N
    H = spzeros(Float64, dim, dim)
    
    for i in 1:N
        j = mod(i, N) + 1  # PBC: site N connects to site 1
        # -XX term between site i and j
        for s in 0:dim-1
            # flip both bits i and j
            si = N - i  # bit position (0-indexed from right)
            sj = N - j
            s_flip = xor(s, (1 << si) | (1 << sj))
            H[s+1, s_flip+1] -= 1.0
        end
        # -hZ term on site i
        for s in 0:dim-1
            si = N - i
            sz = ((s >> si) & 1) == 0 ? 1.0 : -1.0  # |0> -> +1, |1> -> -1
            H[s+1, s+1] -= h * sz
        end
    end
    return H
end

function tfim_ground_state(N::Int, h::Float64)
    H = tfim_hamiltonian(N, h)
    vals, vecs, _ = eigsolve(H, 1, :SR, ishermitian=true)
    return vals[1], vecs[1]
end

function exact_measurement(psi::Vector{<:Number}, sites::Set{Int}, measurement_record::Vector{Int}, N::Int)
    dim = 2^N
    unmeasured = sort([i for i in 1:N if !(i in sites)])
    measured   = sort(collect(sites))
    n_unmeas   = length(unmeasured)
    dim_out    = 2^n_unmeas
    psi_out    = zeros(eltype(psi), dim_out)

    for s in 0:dim-1
        # check if s is consistent with measurement record
        consistent = true
        for (site, outcome) in zip(measured, measurement_record)
            bit_pos = N - site
            bit_val = ((s >> bit_pos) & 1) + 1
            if bit_val != outcome
                consistent = false
                break
            end
        end
        if consistent
            # compute the index in the reduced wavefunction
            s_out = 0
            for (k, site) in enumerate(unmeasured)
                bit_pos = N - site
                bit_val = (s >> bit_pos) & 1
                s_out |= (bit_val << (k-1))
            end
            psi_out[s_out + 1] += psi[s+1]
        end
    end

    prob = norm(psi_out)^2
    psi_out ./= sqrt(prob)
    return prob, psi_out
end


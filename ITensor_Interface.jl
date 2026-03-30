using ITensors, LinearAlgebra, ITensorMPS

include("evolMPS_clean.jl");

function MPS_to_array(psi::MPS)
    N=length(psi)
    As=[];
    for i=1:N
        if(i<N)
            rightind=intersect(inds(psi[i]),inds(psi[i+1]))
        else
            rightind=[]
        end
        if(i>1)
            leftind=intersect(inds(psi[i]),inds(psi[i-1]))
        else
            leftind=[]
        end
        physind=setdiff(inds(psi[i]),union(rightind,leftind))
        MPSinds=vcat(leftind,physind,rightind)
        A=Array(psi[i],MPSinds...)
        push!(As,A)
    end
    As[1]=reshape(As[1],(1,2,2))
    As[end]=reshape(As[end],(2,2,1));
    As = [convert(Array{Float64,3},A) for A in As];
    return As
end

function MPS_to_myMPS(psi::MPS; dir = "l")
    ## transform ITensor MPS to a vector of tensors
    ## dir gives the canonical form direction
    M = myMPS(MPS_to_array(psi));
    if(dir == "l")
        M = canonicalize_left(M);
    else
        M = canonicalize_right(M);
    end
    return M
end

function tfimMPO(sites, h::Float64;bc = "PBC")
    # Input operator terms which define a Hamiltonian
    N = length(sites)
    ampo = AutoMPO()
    for j in 1:N-1
        ampo += -4, "Sx", j, "Sx", j+1
    end

    if(bc == "PBC")
        ampo += -4, "Sx", N, "Sx", 1
    end

    for j in 1:N
        ampo += -2*h, "Sz", j
    end
    return MPO(ampo, sites)
end

function get_Ising_ground_state(N::Int, h::Float64, bc = "PBC"; maxbd::Int = 400, maxsweep::Int = 30, mincutoff::Float64 = 1E-10, verbose = 1)
    sites = siteinds("S=1/2", N)
    psi0 = randomMPS(sites,10)
    sweeps = Sweeps(maxsweep)
    maxdim!(sweeps, 10, 20, 40, 80, 100, maxbd)
    cutoff!(sweeps, mincutoff)
    noise!(sweeps, 1E-6, 1E-7, 1E-8, 0)
    H = tfimMPO(sites, h);
    energy, psi = dmrg(H, psi0, sweeps, outputlevel = verbose);
    return psi
end
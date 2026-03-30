using LinearAlgebra, TensorOperations

struct myMPS{T<:Number}
    TensorList::Array{Array{T,3},1} #List of myMPS tensors that represent the purification 
    #Tensor indices - left bond, system spin, right bond
end

Base.getindex(M::myMPS, i::Int) = M.TensorList[i]

Base.setindex!(M::myMPS{T}, val::Array{T,3}, i::Int) where T<:Number =  M.TensorList[i] = val

Base.length(M::myMPS) = length(M.TensorList)

Base.iterate(M::myMPS, state=1) = state > length(M) ? nothing : (M[state], state+1)

function Base.copy(M::myMPS{T}) where T
    return myMPS([copy(ten) for ten in M.TensorList])
end

phys_dim(M::myMPS) = size(M[1], 2)
max_bond_dim(M::myMPS) = findmax([size(ten,1) for ten in M])[1]

Base.isnan(M::myMPS) = any(isnan, Iterators.flatten(M.TensorList))
minnorm(M::myMPS) = findmin([norm(ten) for ten in M])[1]
maxnorm(M::myMPS) = findmax([norm(ten) for ten in M])[1]


function product_state_init(T::Type, d::Int, N::Int) 
    ## Initialize a product state |0101010101...>
    ## T - data type
    ## d - local dimension
    ## N - number of sites
    Ten_even = zeros(T,1,d,1)
    Ten_odd = zeros(T,1,d,1) 
    Ten_even[1,1,1] = 1.0
    Ten_odd[1,2,1] = 1.0
    myMPSTensors = Array{T,3}[]
    for i in 1:N
        if(i%2==0)
            push!(myMPSTensors, Ten_even)
        else
            push!(myMPSTensors, Ten_odd)
        end
    end
    return myMPS(myMPSTensors)
end

function truncate(S::Vector{<:Real}, max_bd::Int, max_err::Float64)
    ## Given an array S (descending), determine the truncation 
    ## based on which of max bond dimesion or max err is reached
    err = 0.0
    set_bd = max_bd
    for i in length(S):-1:1
        err = err + S[i]^2
        if(err>max_err)
            if(i<max_bd)
                set_bd = i
            end
            break
        end
    end
    return set_bd
end

function canonicalize_left_one_site(M::myMPS, site::Int;truncation = false, max_bd = 1024, max_err = 1E-10, qr_only = false)
    ## A1 := M[site], A2 := M[site+1]
    ## A1 = USV' => A1=U, A2 = SVt (update)
    ## Truncate S if truncation = true
    ## return S and the updated myMPS M
    ## If QR only, then return Q and the updated M
    A1 = M.TensorList[site]
    DL,d,DR = size(A1)
    A1_mat = reshape(A1, (DL*d,DR))
    if !qr_only
        U = nothing; S=nothing; V=nothing;
        try
            U,S,V = svd(A1_mat,alg=LinearAlgebra.DivideAndConquer())
        catch
            U,S,V = svd(A1_mat,alg=LinearAlgebra.QRIteration())
        end
        if(norm(S)<eps(Float64))
             throw("zero norm")
        end
        S = S./norm(S)
        if(truncation == true)
            set_bd = truncate(S,max_bd,max_err)
            trunc_err = norm(S[set_bd+1:end])^2
            if(trunc_err>1E-6)
                println("truncation error:",trunc_err)
            end
            S = S[1:set_bd]
            U = U[:,1:set_bd]
            V = V[:,1:set_bd]
        end
        M.TensorList[site] = reshape(U, (DL,d,length(S)))
        if(site<length(M))
            SVt = diagm(0=>S)*V'
            M.TensorList[site+1] = ncon([SVt, M.TensorList[site+1]],[[-1,1],[1,-2,-3]])
        end
    else
        F = qr(A1_mat)
        M.TensorList[site] = reshape(Matrix(F.Q), DL, d, size(F.Q, 2))
        if site < length(M)
            M.TensorList[site+1] = ncon([Matrix(F.R), M.TensorList[site+1]], [[-1,1],[1,-2,-3]])
        end
        S = nothing
    end
    return S, M
end

function canonicalize_right_one_site(M::myMPS, site::Int; truncation=false, max_bd=1024, max_err=1E-10, qr_only=false)
    ## A1 := M[site], A2 :=M[site-1]
    ## A1 = USV' => A1=V', A2 = US
    ## Truncate S if truncation = true
    ## If QR only, then return nothing and the updated M
    A1 = M.TensorList[site]
    DL, d, DR = size(A1)
    A1_mat = reshape(A1, (DL, DR*d))
    if !qr_only
        U = nothing; S = nothing; V = nothing
        try
            U, S, V = svd(A1_mat, alg=LinearAlgebra.DivideAndConquer())
        catch
            U, S, V = svd(A1_mat, alg=LinearAlgebra.QRIteration())
        end
        if norm(S) < eps(Float64)
            throw("zero norm")
        end
        S = S ./ norm(S)
        if truncation == true
            set_bd = truncate(S, max_bd, max_err)
            trunc_err = norm(S[set_bd+1:end])^2
            if trunc_err > 1E-6
                println("truncation error:", trunc_err)
            end
            S = S[1:set_bd]
            U = U[:, 1:set_bd]
            V = V[:, 1:set_bd]
        end
        M.TensorList[site] = reshape(V', (length(S), d, DR))
        if site > 1
            US = U * diagm(0 => S)
            M.TensorList[site-1] = ncon([US, M.TensorList[site-1]], [[1,-3],[-1,-2,1]])
        end
    else
        # QR on the transpose: A1_mat' = Q R => A1_mat = R' Q'
        F = qr(A1_mat')
        Qt = Matrix(F.Q)  # (DR*d, DR*d) or thin (DR*d, DL)
        Rt = Matrix(F.R)  # upper triangular
        # A1 = Rt' * Qt' => V' = Qt', US = Rt'
        M.TensorList[site] = reshape(Qt', (size(Qt,2), d, DR))
        if site > 1
            M.TensorList[site-1] = ncon([Rt', M.TensorList[site-1]], [[1,-3],[-1,-2,1]])
        end
        S = nothing
    end
    return S, M
end

function canonicalize_left(M::myMPS;truncation = false, max_bd = 1024, max_err = 1E-10)
    ## Return a left canonical form of the purification (normalized automatically)
    N = length(M)
    for i in 1:N
        ~, M = canonicalize_left_one_site(M, i, truncation=truncation,max_bd=max_bd,max_err=max_err, qr_only = true)
    end
    return M
end

function canonicalize_right(M::myMPS;truncation = false, max_bd = 1024, max_err = 1E-10)
    ## Return a right canonical form of the purification (normalized automatically)
    N = length(M)
    for i in N:-1:1
        ~, M = canonicalize_right_one_site(M, i, truncation=truncation,max_bd=max_bd,max_err=max_err, qr_only = true)
    end
    return M
end

function unitary_evol_two_site(M::myMPS, U::Matrix, site::Int, dir = "l"; truncation = false, max_bd = 1024, max_err=1E-10)
    ## Evolve the pure state by U 
    ## Assuming U is two-site
    ## further assuming the two sites are the center of canonical form if truncation = true (important!)
    ## site is the first site # of the unitary (1 to N-1)
    ## the [site] of the two sites is put into left canonical form (if dir = "l")
    ## the [site+1] of the two sites is put into right canonical form (if dir = "r")
    ## return S and M
    myMPSTensors = M.TensorList
    @assert site<length(M)
    A1 = myMPSTensors[site]
    A2 = myMPSTensors[site+1]
    d1 = size(A1,2)
    d2 = size(A2,2)
    DL = size(A1,1)
    DR = size(A2,3)
    U = reshape(U,(d1,d2,d1,d2)) # site 1 ket, site 2 ket, site 1 bra, site 2 bra
    A_evol = ncon([A1,A2,U],[[-1,1,2],[2,3,-4],[1,3,-2,-3]])
    A_evol_mat = reshape(A_evol,(DL*d1,DR*d2))
    U2 = nothing; S2=nothing; V2=nothing;
    try
        U2,S2,V2 = svd(A_evol_mat,alg=LinearAlgebra.DivideAndConquer())
    catch
        U2,S2,V2 = svd(A_evol_mat,alg=LinearAlgebra.QRIteration())
    end
    if(truncation == true)
        set_bd = truncate(S2, max_bd, max_err)
        trunc_err = norm(S2[set_bd+1:end])^2
        if(trunc_err>1E-6)
            println("truncation error:",trunc_err)
        end
        S2 = S2[1:set_bd]
        U2 = U2[:,1:set_bd]
        V2 = V2[:,1:set_bd]
    end
    if(dir == "l")
        AL = reshape(U2, (DL,d1,length(S2)))
        AR = reshape(diagm(0=>S2)*V2',(length(S2),d2,DR))
    else
        AL = reshape(U2*diagm(0=>S2), (DL,d1,length(S2)))
        AR = reshape(V2',(length(S2),d2,DR))
    end
    M.TensorList[site] = AL
    M.TensorList[site+1] = AR    
    return S2, M
end

function apply_onsite_unitary!(M::myMPS, U::Matrix, site::Int)
    ### Apply onsite unitary, does not shift the canonical center
    M[site] = ncon([M[site], U], [[-1,1,-3],[-2,1]])
    return M
end

function apply_onsite_unitary!(M::myMPS, U::Matrix, sites::Union{Vector{Int}, Set{Int}})
    ### Apply onsite unitary, does not shift the canonical center
    for site in sites
        M = apply_onsite_unitary!(M, U, site)
    end
    return M
end

apply_TM_l(A::Array{<:Number,3},B::Array{<:Number,3},l::Array{<:Number,2})=ncon([A,conj.(B),l],[[3,2,-2],[1,2,-1],[1,3]])
apply_TM_r(A::Array{<:Number,3},B::Array{<:Number,3},r::Array{<:Number,2})=ncon([A,conj.(B),r],[[-1,2,1],[-2,2,3],[1,3]])

function expect_values_onsite(l::Array{<:Number,2},Ac::Array{<:Number,3},P::Array{<:Matrix{<:Number},1},r::Array{<:Number,2})
    ## Assuming P add up to identity, so the last probability can be computed by 1-others
    vs = zeros(length(P))
    for i in 1:length(P)-1
        prob = ncon([l,Ac,conj.(Ac),P[i],r],[[3,1],[1,2,6],[3,4,7],[2,4],[6,7]])[1]
        vs[i] = real(prob)
    end
    vs[end] = 1.0-sum(vs[1:end-1])
    return vs
end

function projective_measurement_tensor_central(Ac::Array{<:Number,3}, Ubasis::AbstractMatrix)
    # Ubasis columns encode the basis vectors
    @tensor Ac_meas[l,s,r] := Ac[l,s0,r] * conj(Ubasis[s0,s]) 
    ps = [sum(abs2, Ac_meas[:,i,:]) for i in axes(Ac_meas,2)]
    return ps, Ac_meas
end

function projective_measurement_tensor_central(Ac::Array{<:Number,3}, Ubasis::String)
    if Ubasis == "Z"
        U = Matrix(I, 2, 2)
    elseif Ubasis == "X"
        U = [1. 1.; 1. -1.] ./ sqrt(2)
    else
        error("measurement basis not specified!")
    end
    return projective_measurement_tensor_central(Ac, U)
end

function sample_outcome(ps)
    return searchsortedfirst(cumsum(ps), rand())
end

function projective_measurement!(M::myMPS, Mwork::myMPS, Ubasis::Union{AbstractMatrix, String}, sites::Set{Int}; dir = "l")
    N = length(M)
    p_out = 1.0
    measurement_record = Vector{Int}(undef, length(sites))
    meas_idx = 1

    if dir == "l"
        last_meas = maximum(sites)
        work_idx = 1
        for i in 1:N
            if i in sites
                ps, Ac_meas = projective_measurement_tensor_central(M[i], Ubasis)
                ix = sample_outcome(ps)
                p_out *= ps[ix]
                measurement_record[meas_idx] = ix
                meas_idx += 1
                Ac_out = Ac_meas[:, ix, :] ./ sqrt(ps[ix])
                if i < N
                    M.TensorList[i+1] = ncon([Ac_out, M.TensorList[i+1]], [[-1, 1], [1, -2, -3]])
                elseif work_idx > 1
                    Mwork.TensorList[end] = ncon([Mwork.TensorList[end], Ac_out], [[-1, -2, 1], [1, -3]])
                end
            elseif i > last_meas
                # after last measurement, just copy — already in RCF
                Mwork.TensorList[work_idx] = M[i]
                work_idx += 1
            else
                _, M = canonicalize_left_one_site(M, i, qr_only = true)
                Mwork.TensorList[work_idx] = M[i]
                work_idx += 1
            end
        end

    elseif dir == "r"
        first_meas = minimum(sites)
        work_idx = length(Mwork)
        for i in N:-1:1
            if i in sites
                ps, Ac_meas = projective_measurement_tensor_central(M[i], Ubasis)
                ix = sample_outcome(ps)
                p_out *= ps[ix]
                measurement_record[meas_idx] = ix
                meas_idx += 1
                Ac_out = Ac_meas[:, ix, :] ./ sqrt(ps[ix])
                if i > 1
                    M.TensorList[i-1] = ncon([M.TensorList[i-1], Ac_out], [[-1, -2, 1], [1, -3]])
                elseif work_idx < length(Mwork)
                    Mwork.TensorList[begin] = ncon([Ac_out, Mwork.TensorList[begin]], [[-1, 1], [1, -2, -3]])
                end
            elseif i < first_meas
                # after last measurement, just copy — already in LCF
                Mwork.TensorList[work_idx] = M[i]
                work_idx -= 1
            else
                _, M = canonicalize_right_one_site(M, i, qr_only = true)
                Mwork.TensorList[work_idx] = M[i]
                work_idx -= 1
            end
        end
    end

    return measurement_record, p_out, Mwork
end

function mps_to_wavefunction(M::myMPS)
    N = length(M)
    psi = reshape(M[1], size(M[1], 2), size(M[1], 3))  # (d, DR)
    for i in 2:N
        DL, d, DR = size(M[i])
        psi = reshape(reshape(psi, :, DL) * reshape(M[i], DL, d*DR), size(psi,1)*d, DR)
    end
    return vec(psi)
end

function mps_to_wavefunction_reduced(M::myMPS,lsub::Int)
    ## Purification of the first lsub site, assuming RCF
    psi = reshape(M[1], size(M[1], 2), size(M[1], 3))  # (d, DR)
    for i in 2:lsub
        DL, d, DR = size(M[i])
        psi = reshape(reshape(psi, :, DL) * reshape(M[i], DL, d*DR), size(psi,1)*d, DR)
    end
    return psi
end
                
            
        
        
    
    
    






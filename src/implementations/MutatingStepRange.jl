# Copyright (c) 2019 MutableArithmetics.jl contributors
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v.2.0. If a copy of the MPL was not distributed with this file, You can obtain
# one at http://mozilla.org/MPL/2.0/.

# This file contains methods to implement the MutableArithmetics API for a new
# MutatingStepRange type. This feature was originally designed because of a
# discussion in the julialang/julia issue #39008:
# https://github.com/JuliaLang/julia/issues/39008

struct MutatingStepRange{T<:Number,S} <: AbstractRange{T}
    range::StepRange{T,S}
    function MutatingStepRange{T,S}(
        start::T,
        step::S,
        stop::T,
    ) where {T<:Number,S}
        return new{T,S}(StepRange{T,S}(start, step, stop))
    end
end

function MutatingStepRange(start::T, step::S, stop::T) where {T<:Number,S}
    return MutatingStepRange{T,S}(start, step, stop)
end

Base.parent(r::MutatingStepRange) = getfield(r, :range)

# Expose the same start, step, and stop properties as the wrapped range.
function Base.getproperty(r::MutatingStepRange, name::Symbol)
    return getproperty(parent(r), name)
end

function Base.propertynames(r::MutatingStepRange, private::Bool = false)
    return propertynames(parent(r), private)
end

Base.first(r::MutatingStepRange) = first(parent(r))
Base.last(r::MutatingStepRange) = last(parent(r))
Base.step(r::MutatingStepRange) = step(parent(r))
Base.length(r::MutatingStepRange) = length(parent(r))
Base.isempty(r::MutatingStepRange) = isempty(parent(r))
Base.reverse(r::MutatingStepRange) = reverse(parent(r))

function Base.iterate(r::MutatingStepRange)
    if isempty(r)
        return
    end
    state = copy_if_mutable(first(r))
    return (state, state)
end

function Base.iterate(r::MutatingStepRange{T}, i) where {T}
    if i == last(r)
        return
    end
    next = convert(T, operate!!(+, i, step(r)))
    return (next, next)
end

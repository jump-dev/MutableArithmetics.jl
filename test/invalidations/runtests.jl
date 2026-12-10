# Copyright (c) 2019 MutableArithmetics.jl contributors
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v.2.0. If a copy of the MPL was not distributed with this file, You can obtain
# one at http://mozilla.org/MPL/2.0/.

# Measure the first import in a fresh process after MA's dependencies load.
import LinearAlgebra, SparseArrays
using Test
using SnoopCompileCore

invs = @snoop_invalidations import MutableArithmetics
import SnoopCompile

@testset "Import invalidations" begin
    trees = SnoopCompile.invalidation_trees(invs)
    show(stderr, MIME"text/plain"(), trees)
    println(stderr)
    @test sum(SnoopCompile.countchildren, trees; init = 0) == 0
end

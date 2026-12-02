@testitem "Beta and F logarithmic tails below probability precision" begin
    using StatsFuns

    # For integer a, the upper Beta(a, b) probability has the independent finite
    # sum (1-x)^b * sum((b)_k * x^k / k!, k=0:a-1). Work in log space so the
    # reference does not underflow or subtract a probability from one.
    function upper_logref(a, b, x)
        return setprecision(512) do
            z, shape = BigFloat(x), BigFloat(b)
            term = one(z)
            total = term
            for k in 1:(Int(a) - 1)
                term *= (shape + k - 1) * z / k
                total += term
            end
            shape * log1p(-z) + log(total)
        end
    end

    @testset "Beta upper tail ($T)" for T in (Float32, Float64)
        cases = [(T(a), T(b), T(x)) for a in (1, 5) for b in (500, 50000) for x in (0.25, 1 / 3, 0.75)]
        append!(
            cases, [
                (T(1), T(1.0e16), T(1.0e-12)),
                (T(1), T(1.0e20), T(1.0e-16)),
                (T(1), T(-log(floatmin(T)) + 1), T(-expm1(-1))),
            ]
        )
        for (a, b, x) in cases
            expected = T(upper_logref(a, b, x))
            actual = @inferred betalogccdf(a, b, x)
            @test actual isa T
            @test isfinite(actual)
            @test actual ≈ expected rtol = 64eps(T)
        end
        @test betalogccdf(T(1), T(50000), T(-1)) == 0
        @test betalogccdf(T(1), T(50000), T(0)) == 0
        @test betalogccdf(T(1), T(50000), T(1)) == -Inf
        @test betalogccdf(T(1), T(50000), T(2)) == -Inf
        @test isnan(betalogccdf(T(1), T(50000), T(NaN)))
    end

    # These cases regress when F log-CDF swaps to an upper beta tail that has
    # already underflowed. Include the reciprocal F identity for log-CCDF.
    @testset "F log tails ($T)" for T in (Float32, Float64)
        for (ν1, ν2, x) in ((T(100000), T(2), T(0.00004)), (T(1000), T(10), T(0.02)))
            expected = setprecision(512) do
                n, m, z = BigFloat(ν1), BigFloat(ν2), BigFloat(x)
                T(upper_logref(m / 2, n / 2, m / (n * z + m)))
            end
            @test isfinite(@inferred(fdistlogcdf(ν1, ν2, x)))
            @test fdistlogcdf(ν1, ν2, x) ≈ expected rtol = 64eps(T)
            @test isfinite(@inferred(fdistlogccdf(ν2, ν1, inv(x))))
            @test fdistlogccdf(ν2, ν1, inv(x)) ≈ expected rtol = 64eps(T)
        end
    end
end

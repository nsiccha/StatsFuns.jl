@testitem "F and Student-t transform overflow" begin
    using StatsFuns

    logcomplement(l) = l < -log(big(2)) ? log1p(-exp(l)) : log(-expm1(l))

    @testset "F closed forms ($T)" for T in (Float32, Float64)
        xs = T[floatmax(T), sqrt(floatmax(T)), floatmin(T), nextfloat(zero(T))]
        for n in T.((0.2, 1, 2, 10)), x in xs
            lp, lq = setprecision(256) do
                nb, xb = BigFloat(n), BigFloat(x)
                (-nb / 2 * log1p(2 / (nb * xb)), -nb / 2 * log1p(2 * xb / nb))
            end
            for (ν1, ν2, logp, logq) in (
                (n, T(2), lp, logcomplement(lp)),
                (T(2), n, logcomplement(lq), lq),
            )
                for (f, expected) in ((fdistcdf, exp(logp)), (fdistccdf, exp(logq)),
                    (fdistlogcdf, logp), (fdistlogccdf, logq))
                    value = @inferred f(ν1, ν2, x)
                    @test value isa T
                    @test value ≈ T(expected) rtol=512eps(T) atol=nextfloat(zero(T))
                end
            end
        end
    end

    @testset "Student-t exact tails ($T)" for T in (Float32, Float64)
        for x in T[sqrt(floatmax(T)), 2sqrt(floatmax(T)), floatmax(T)]
            for n in (1, 2)
                logq = setprecision(256) do
                    xb = BigFloat(x)
                    n == 1 ? log(atan(inv(xb)) / big(pi)) :
                        -log(hypot(xb, sqrt(big(2)))) - log(hypot(xb, sqrt(big(2))) + xb)
                end
                for (f, y, expected) in (
                    (tdistcdf, -x, exp(logq)), (tdistccdf, x, exp(logq)),
                    (tdistlogcdf, -x, logq), (tdistlogccdf, x, logq),
                    (tdistlogcdf, x, log1p(-exp(logq))),
                    (tdistlogccdf, -x, log1p(-exp(logq))),
                )
                    value = @inferred f(T(n), y)
                    @test value isa T
                    @test value ≈ T(expected) rtol=512eps(T) atol=nextfloat(zero(T))
                end
            end
        end
    end

    # Independent 100-digit mpmath incomplete-beta references. These cover
    # fractional shapes as well as a probability below Float64's range.
    for (ν, x, p, lp) in (
        (0.2, 1e155, 3.759310179212676750662529e-32, -72.35848749821440098815339),
        (0.2, 1e308, 9.442960231000133750793667e-63, -142.8175913438322028311305),
        (0.5, 1e155, 1.0141455301466057363795e-78, -179.5875908378100637058804),
        (0.5, 1e308, 3.207009754142228985798631e-155, -355.7353504518545585351582),
        (10.0, 1e308, 0.0, -7082.544350855338453561974),
    )
        @test tdistccdf(ν, x) ≈ p rtol=512eps(Float64)
        @test tdistlogccdf(ν, x) ≈ lp rtol=512eps(Float64)
    end
    @test tdistccdf(1, typemax(Int)) ≈ atan(inv(float(typemax(Int)))) / pi

    for (ν1, ν2) in ((1e308, 1e-308), (1e-308, 1e308))
        @test fdistcdf(ν1, ν2, 0.0) == 0
        @test fdistccdf(ν1, ν2, 0.0) == 1
        @test fdistcdf(ν1, ν2, Inf) == 1
        @test fdistccdf(ν1, ν2, Inf) == 0
    end

    @testset "Support and special values" for T in (Float32, Float64)
        for f in (fdistcdf, fdistccdf, fdistlogcdf, fdistlogccdf)
            @test isnan(f(T(2), T(2), T(NaN)))
        end
        @test fdistcdf(T(2), T(2), T(-Inf)) == 0
        @test fdistccdf(T(2), T(2), T(Inf)) == 0
        @test fdistlogcdf(T(2), T(2), T(-Inf)) == -Inf
        @test fdistlogccdf(T(2), T(2), T(Inf)) == -Inf
        @test tdistcdf(T(1), T(0)) == T(0.5)
        @test tdistcdf(T(1), T(-Inf)) == 0
        @test tdistccdf(T(1), T(Inf)) == 0
        @test tdistlogcdf(T(1), T(-Inf)) == -Inf
        @test tdistlogccdf(T(1), T(Inf)) == -Inf
        @test isnan(tdistcdf(T(1), T(NaN)))
        @test isnan(tdistlogcdf(T(1), T(NaN)))
        @test tdistcdf(T(Inf), T(2)) == normcdf(T(2))
        @test tdistlogcdf(T(Inf), T(-2)) == normlogcdf(T(-2))
    end
end

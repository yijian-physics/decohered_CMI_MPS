using Plots, LsqFit

function loglog_with_fitting(x,y)
    # loglog plot
    plot(x, y, xscale=:log10, yscale=:log10, marker=:circle, label="data")

    # fit power law y = a * x^b by fitting log(y) = log(a) + b*log(x)
    model(x, p) = p[1] .+ p[2] .* x  # linear model in log space
    xlog = log10.(x)
    ylog = log10.(y)
    fit = curve_fit(model, xlog, ylog, [0.0, 1.0])  # initial guess [log(a), b]
    a = 10^fit.param[1]
    b = fit.param[2]
    println("y = $(a) * x^$(b)")

    # overlay fit
    xfit = range(minimum(x), maximum(x), length=100)
    plot!(xfit, a .* xfit .^ b, label="fit: x^$(round(b, digits=3))", linestyle=:dash)
end